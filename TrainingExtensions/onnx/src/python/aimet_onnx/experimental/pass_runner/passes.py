# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

"""Pass definitions for the experimental ONNX pass runner."""

# pylint: disable=arguments-differ, arguments-renamed

import abc
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Literal, Optional

import numpy as np
import onnx

from aimet_onnx import QSpec, QuantizationSimModel, int8, qtype
from aimet_onnx.quantsim import QuantScheme
from aimet_onnx.llm_topology import LlmTopology


def _validate_bool(name: str, value: object) -> None:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")


def _validate_positive_int(name: str, value: object) -> None:
    if not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")


def _validate_precision(
    name: str,
    value: object,
    *,
    allow_none: bool = False,
    allow_qspec: bool = False,
) -> None:
    if value is None:
        if not allow_none:
            raise ValueError(f"{name} must not be None")
        return

    if isinstance(value, str):
        try:
            qtype.from_string(value)
        except ValueError as error:
            raise ValueError(f"invalid {name}: {error}") from error
        return

    valid_types = (qtype, QSpec) if allow_qspec else (qtype,)
    if not isinstance(value, valid_types):
        expected = ", ".join(("str", *(t.__name__ for t in valid_types)))
        raise TypeError(
            f"{name} must be one of ({expected}), got {type(value).__name__}"
        )


def _validate_inputs(name: str, inputs: object, container: type) -> None:
    """Check the container type without inspecting or consuming its contents."""
    if isinstance(inputs, (str, bytes, Mapping, np.ndarray)) or not isinstance(
        inputs, container
    ):
        raise TypeError(
            f"{name} must be {container.__name__}[Mapping[str, np.ndarray]], "
            f"got {type(inputs).__name__}"
        )


@dataclass(frozen=True)
class Pass(abc.ABC):
    """A single step of a quantization workflow."""

    input_type: ClassVar[type]
    output_type: ClassVar[type]
    requires_topology: ClassVar[bool] = False

    def __post_init__(self) -> None:
        """Validate pass arguments immediately after construction."""
        self.validate()

    def validate(self) -> None:
        """Validate pass arguments."""

    @abc.abstractmethod
    def apply(self, target: Any, *args: Any, **kwargs: Any) -> Any:
        """Apply this pass to its target and return the resulting target."""
        raise NotImplementedError


@dataclass(frozen=True)
class ModelPass(Pass):
    """A pass which transforms an ONNX model."""

    input_type: ClassVar[type] = onnx.ModelProto
    output_type: ClassVar[type] = onnx.ModelProto

    @abc.abstractmethod
    def apply(self, model: onnx.ModelProto, *args, **kwargs) -> onnx.ModelProto:
        pass


@dataclass(frozen=True)
class SimPass(Pass):
    """A pass which transforms a ``QuantizationSimModel``."""

    input_type: ClassVar[type] = QuantizationSimModel
    output_type: ClassVar[type] = QuantizationSimModel

    @abc.abstractmethod
    def apply(self, sim: QuantizationSimModel, *args, **kwargs) -> QuantizationSimModel:
        pass


@dataclass(frozen=True)
class SpinQuant(ModelPass):
    """
    Apply SpinQuant rotations to the model's weights.

    Args:
        enable_r1: If True, apply spinquant R1 rotation.
        enable_r2: If True, apply spinquant R2 rotation.
        enable_r3: If True, apply spinquant R3 rotation.
    """

    requires_topology: ClassVar[bool] = True

    enable_r1: bool = True
    enable_r2: bool = False
    enable_r3: bool = False

    def validate(self) -> None:
        _validate_bool("enable_r1", self.enable_r1)
        _validate_bool("enable_r2", self.enable_r2)
        _validate_bool("enable_r3", self.enable_r3)
        if not any((self.enable_r1, self.enable_r2, self.enable_r3)):
            raise ValueError("SpinQuant requires at least one enabled rotation")

    def apply(self, model: onnx.ModelProto, topology: LlmTopology) -> onnx.ModelProto:
        from aimet_onnx.spinquant import apply_spinquant

        apply_spinquant(
            model,
            enable_r1=self.enable_r1,
            enable_r2=self.enable_r2,
            enable_r3=self.enable_r3,
            topology=topology,
        )
        return model


@dataclass(frozen=True)
class ConfigureLLM(SimPass):
    """
    Configure precision of LLM model.

    Args:
        kv_cache_type: Quantization precision for key/value cache tensors
        backbone_weight_type: Quantization precision for all conv/linear layer weights
        lm_head_weight_type: Quantization precision for lm head weight
    """

    requires_topology: ClassVar[bool] = True

    kv_cache_type: Optional[qtype | str] = None
    backbone_weight_type: Optional[qtype | str | QSpec] = None
    lm_head_weight_type: Optional[qtype | str | QSpec] = None

    def validate(self) -> None:
        _validate_precision("kv_cache_type", self.kv_cache_type, allow_none=True)
        _validate_precision(
            "backbone_weight_type",
            self.backbone_weight_type,
            allow_none=True,
            allow_qspec=True,
        )
        _validate_precision(
            "lm_head_weight_type",
            self.lm_head_weight_type,
            allow_none=True,
            allow_qspec=True,
        )

    def apply(
        self, sim: QuantizationSimModel, topology: LlmTopology
    ) -> QuantizationSimModel:
        from aimet_onnx.llm_configurator import configure_llm

        configure_llm(
            sim,
            topology=topology,
            kv_cache_type=self.kv_cache_type,
            backbone_weight_type=self.backbone_weight_type,
            lm_head_weight_type=self.lm_head_weight_type,
        )
        return sim


@dataclass(frozen=True)
class SeqMSE(SimPass):
    """
    Run Sequential MSE for quantized weight optimization.

    Args:
        inputs: Representative inputs to use during optimization.
    """

    inputs: Collection[Mapping[str, np.ndarray]]
    num_candidates: int = 20
    nodes_to_exclude: list[str] | None = None

    def validate(self) -> None:
        _validate_inputs("inputs", self.inputs, Collection)
        _validate_positive_int("num_candidates", self.num_candidates)
        if self.nodes_to_exclude is not None:
            if not isinstance(self.nodes_to_exclude, list) or not all(
                isinstance(name, str) for name in self.nodes_to_exclude
            ):
                raise TypeError("nodes_to_exclude must be a list of strings or None")

    def apply(self, sim: QuantizationSimModel) -> QuantizationSimModel:
        from aimet_onnx.sequential_mse.seq_mse import apply_seq_mse

        apply_seq_mse(
            sim,
            inputs=self.inputs,
            num_candidates=self.num_candidates,
            nodes_to_exclude=self.nodes_to_exclude,
        )
        return sim


@dataclass(frozen=True)
class AdaScale(SimPass):
    """
    Run AdaScale for quantized weight optimization.

    Args:
        inputs: Representative inputs to use during optimization
        num_iterations: number of optimization steps to take per block
    """

    requires_topology: ClassVar[bool] = True

    inputs: Collection[Mapping[str, np.ndarray]]
    num_iterations: int = 1500

    def validate(self) -> None:
        _validate_inputs("inputs", self.inputs, Collection)
        _validate_positive_int("num_iterations", self.num_iterations)

    def apply(self, sim, topology):
        from aimet_onnx.adascale.adascale_optimizer import (
            AdaScaleModelConfig,
            apply_adascale,
        )

        # Note: Uses default adascale LR parameters.
        # model_type attr is never accessed and can be left empty
        config = AdaScaleModelConfig("")

        apply_adascale(
            sim=sim,
            inputs=self.inputs,
            adascale_model_config=config,
            num_iterations=self.num_iterations,
            topology=topology,
        )
        return sim


@dataclass(frozen=True)
class QuantSimInit(Pass):
    """Instantiate a ``QuantizationSimModel`` from a model."""

    input_type: ClassVar[type] = onnx.ModelProto
    output_type: ClassVar[type] = QuantizationSimModel

    param_type: str | qtype = int8
    activation_type: str | qtype = int8
    quant_scheme: str | QuantScheme = QuantScheme.min_max
    config_file: Optional[str] = None
    user_onnx_libs: Optional[list[str]] = None
    providers: Optional[Sequence[str | tuple[str, dict[Any, Any]]]] = None
    path: Optional[str] = None
    session_options_kwargs: Optional[dict[str, Any]] = None

    def validate(self) -> None:
        _validate_precision("param_type", self.param_type)
        _validate_precision("activation_type", self.activation_type)

        if isinstance(self.quant_scheme, str):
            QuantScheme.from_str(self.quant_scheme)
        elif not isinstance(self.quant_scheme, QuantScheme):
            raise TypeError(
                "quant_scheme must be a QuantScheme or string alias, "
                f"got {type(self.quant_scheme).__name__}"
            )

    def apply(self, model: onnx.ModelProto) -> QuantizationSimModel:
        return QuantizationSimModel(
            model,
            param_type=self.param_type,
            activation_type=self.activation_type,
            quant_scheme=self.quant_scheme,
            config_file=self.config_file,
            user_onnx_libs=self.user_onnx_libs,
            providers=self.providers,
            path=self.path,
            session_options_kwargs=self.session_options_kwargs,
        )


@dataclass(frozen=True)
class ComputeEncodings(SimPass):
    """Calibrate the sim's quantizers with ``compute_encodings``."""

    inputs: Iterable[Mapping[str, np.ndarray]]

    def validate(self) -> None:
        _validate_inputs("inputs", self.inputs, Iterable)

    def apply(self, sim: QuantizationSimModel) -> QuantizationSimModel:
        sim.compute_encodings(self.inputs)
        return sim


@dataclass(frozen=True)
class ExportQDQ(Pass):
    """Export the sim to an ONNX QDQ model with ``to_onnx_qdq``."""

    input_type: ClassVar[type] = QuantizationSimModel
    output_type: ClassVar[type] = onnx.ModelProto

    export_int32_bias: bool = False
    prequantize_constants: bool = False
    force_activation_as: Literal["unsigned", "signed"] | None = "unsigned"

    def validate(self) -> None:
        _validate_bool("export_int32_bias", self.export_int32_bias)
        _validate_bool("prequantize_constants", self.prequantize_constants)
        if self.force_activation_as not in ("unsigned", "signed", None):
            raise ValueError(
                "force_activation_as must be 'unsigned', 'signed', or None, "
                f"got {self.force_activation_as!r}"
            )

    def apply(self, sim: QuantizationSimModel) -> onnx.ModelProto:
        return sim.to_onnx_qdq(
            export_int32_bias=self.export_int32_bias,
            prequantize_constants=self.prequantize_constants,
            force_activation_as=self.force_activation_as,
        )
