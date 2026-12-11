# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the experimental ONNX pass runner."""

from collections.abc import Collection
from unittest import mock

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
from onnx import numpy_helper

from aimet_onnx import QuantizationSimModel
from aimet_onnx.adascale.adascale_optimizer import AdaScaleModelConfig
from aimet_onnx.experimental.pass_runner.passes import (
    AdaScale,
    ComputeEncodings,
    ConfigureLLM,
    ExportQDQ,
    ModelPass,
    QuantSimInit,
    SeqMSE,
    SpinQuant,
)
from aimet_onnx.experimental.pass_runner.runner import (
    _map_data_fields,
    run_passes,
    validate_passes,
)
from aimet_onnx.llm_topology import analyze_llm_topology

from .models.style_decoders import (
    _B,
    _SEQ,
    _VOCAB,
    _export_decoder_with_ids,
    LlamaStyleDecoder,
    STRUCTURAL_MODEL_TYPE,
)
from .models.transformer_blocks import sha_gqa_decoder

RUNNER = "aimet_onnx.experimental.pass_runner.runner"


_INPUTS = [{"input": np.ones((1, 2), dtype=np.float32)}]

_TOKEN_IDS = [
    {"input": np.random.default_rng(0).integers(0, _VOCAB, (_B, _SEQ)).astype(np.int64)}
]


@pytest.fixture(scope="module", name="decoder_path")
def saved_decoder_model(tmp_path_factory):
    """Decoder saved to disk, since the runner loads its model from a path."""
    torch.manual_seed(0)
    # The optional past_value input is dangling, with no matching cache output,
    # which configure_llm rejects as an inconsistent topology.
    proto = _export_decoder_with_ids(LlamaStyleDecoder(), add_value_input=False)
    path = tmp_path_factory.mktemp("pass_runner") / "decoder.onnx"
    onnx.save(proto, str(path))
    return str(path)


@pytest.fixture(scope="module", name="topology")
def analyzed_topology(decoder_path):
    return analyze_llm_topology(onnx.load(decoder_path), STRUCTURAL_MODEL_TYPE)


class LazyInputs(Collection):
    """Collection whose contents must not be accessed during pass construction."""

    def __contains__(self, item):
        raise AssertionError("input collection was accessed")

    def __iter__(self):
        raise AssertionError("input collection was accessed")

    def __len__(self):
        raise AssertionError("input collection was accessed")


class TestPassValidation:
    def test_spinquant_requires_enabled_rotation(self):
        with pytest.raises(ValueError, match="at least one enabled rotation"):
            SpinQuant(enable_r1=False, enable_r2=False, enable_r3=False)

    def test_spinquant_rejects_non_boolean_flag(self):
        with pytest.raises(TypeError, match="enable_r1 must be a bool"):
            SpinQuant(enable_r1=1)

    def test_configure_llm_rejects_invalid_qtype(self):
        with pytest.raises(ValueError, match="kv_cache_type.*not a defined qtype"):
            ConfigureLLM(kv_cache_type="invalid")

    @pytest.mark.parametrize("pass_type", [SeqMSE, AdaScale, ComputeEncodings])
    def test_data_pass_accepts_iterable(self, pass_type):
        assert pass_type(inputs=iter(_INPUTS)).inputs is not None

    @pytest.mark.parametrize("pass_type", [SeqMSE, AdaScale, ComputeEncodings])
    @pytest.mark.parametrize("inputs", [42, np.ones((1, 2))])
    def test_data_pass_rejects_non_iterable(self, pass_type, inputs):
        with pytest.raises(TypeError, match="must be Iterable"):
            pass_type(inputs=inputs)

    def test_optimization_pass_validation_does_not_access_inputs(self):
        inputs = LazyInputs()

        assert SeqMSE(inputs=inputs).inputs is inputs
        assert AdaScale(inputs=inputs).inputs is inputs

    @pytest.mark.parametrize(
        "pass_type, field", [(SeqMSE, "num_candidates"), (AdaScale, "num_iterations")]
    )
    def test_optimization_pass_requires_positive_count(self, pass_type, field):
        with pytest.raises(ValueError, match="must be positive"):
            pass_type(inputs=_INPUTS, **{field: 0})

        with pytest.raises(TypeError, match="must be an int"):
            pass_type(inputs=_INPUTS, **{field: 1.5})

    def test_quantsim_init_rejects_invalid_qtype(self):
        with pytest.raises(ValueError, match="param_type.*not a defined qtype"):
            QuantSimInit(param_type="invalid")

    def test_quantsim_init_rejects_invalid_quant_scheme(self):
        with pytest.raises(ValueError, match="invalid"):
            QuantSimInit(quant_scheme="invalid")

    def test_export_qdq_rejects_invalid_activation_signedness(self):
        with pytest.raises(ValueError, match="force_activation_as"):
            ExportQDQ(force_activation_as="invalid")


class TestPassApplication:
    def test_spinquant_forwards_rotation_flags(self):
        pass_def = SpinQuant(enable_r2=True)
        model = mock.sentinel.model
        topology = mock.Mock(past_value_input_names=[], past_key_input_names=[])

        with mock.patch("aimet_onnx.spinquant.apply_spinquant") as apply_spinquant:
            result, _ = pass_def.apply(model, topology)

        assert result is model
        apply_spinquant.assert_called_once_with(
            model,
            enable_r1=True,
            enable_r2=True,
            enable_r3=False,
            topology=topology,
        )

    def test_configure_llm_forwards_precisions(self):
        pass_def = ConfigureLLM(kv_cache_type="int16", backbone_weight_type="int4")
        sim = mock.sentinel.sim
        topology = mock.sentinel.topology

        with mock.patch("aimet_onnx.llm_configurator.configure_llm") as configure_llm:
            result, input_map = pass_def.apply(sim, topology)

        assert result is sim
        assert input_map is None
        configure_llm.assert_called_once_with(
            sim,
            topology=topology,
            kv_cache_type="int16",
            backbone_weight_type="int4",
            lm_head_weight_type=None,
        )

    def test_seq_mse_forwards_inputs(self):
        pass_def = SeqMSE(
            inputs=_INPUTS,
            num_candidates=12,
            nodes_to_exclude=["excluded"],
        )
        sim = mock.sentinel.sim

        with mock.patch(
            "aimet_onnx.sequential_mse.seq_mse.apply_seq_mse"
        ) as apply_seq_mse:
            result, input_map = pass_def.apply(sim)

        assert result is sim
        assert input_map is None
        apply_seq_mse.assert_called_once_with(
            sim,
            inputs=_INPUTS,
            num_candidates=12,
            nodes_to_exclude=["excluded"],
        )

    def test_adascale_forwards_inputs(self):
        pass_def = AdaScale(inputs=_INPUTS, num_iterations=10)
        sim = mock.sentinel.sim
        topology = mock.sentinel.topology

        with mock.patch(
            "aimet_onnx.adascale.adascale_optimizer.apply_adascale"
        ) as apply_adascale:
            result, input_map = pass_def.apply(sim, topology)

        assert result is sim
        assert input_map is None
        apply_adascale.assert_called_once_with(
            sim=sim,
            inputs=_INPUTS,
            adascale_model_config=AdaScaleModelConfig(""),
            num_iterations=10,
            topology=topology,
        )


class TestWorkflowValidation:
    def test_valid_quantization_workflow(self):
        validate_passes(
            [
                QuantSimInit(),
                ComputeEncodings(_INPUTS),
                ExportQDQ(),
            ]
        )

    def test_export_requires_compute_encodings(self):
        with pytest.raises(RuntimeError, match="ComputeEncodings"):
            validate_passes([QuantSimInit(), ExportQDQ()])

    @pytest.mark.parametrize(
        "passes, match",
        [
            pytest.param(
                [ConfigureLLM()],
                "ConfigureLLM expects QuantizationSimModel, but workflow input "
                "produces ModelProto",
                id="sim_pass_without_quantsim_init",
            ),
            pytest.param(
                [QuantSimInit(), SpinQuant()],
                "SpinQuant expects ModelProto, but pass QuantSimInit produces "
                "QuantizationSimModel",
                id="model_pass_after_quantsim_init",
            ),
        ],
    )
    def test_rejects_pass_whose_input_type_is_unmet(self, passes, match):
        with pytest.raises(RuntimeError, match=match):
            validate_passes(passes)

    def test_rejects_non_pass(self):
        with pytest.raises(TypeError, match="Expected a Pass instance, got str"):
            validate_passes(["QuantSimInit()"])


class _Failing(ModelPass):
    """Fake pass that fails, to exercise run_passes' error path."""

    # Narrows Pass.apply's (target, *args, **kwargs) signature like the real passes.
    # pylint: disable=arguments-differ, arguments-renamed, unused-argument
    def apply(self, model):
        raise ValueError("foo")


class TestRunPasses:
    @pytest.fixture
    def logger(self):
        with mock.patch(f"{RUNNER}._logger") as logger:
            yield logger

    def test_raises_if_topology_required_but_missing(self, decoder_path):
        with pytest.raises(RuntimeError, match="SpinQuant"):
            run_passes(decoder_path, [SpinQuant()])

    def test_forwards_given_topology_to_pass(self, decoder_path, topology):
        with mock.patch("aimet_onnx.spinquant.apply_spinquant") as apply_spinquant:
            run_passes(decoder_path, [SpinQuant()], topology)

        assert apply_spinquant.call_args.kwargs["topology"] is topology

    def test_logs_and_reraises_on_pass_failure(self, decoder_path, logger):
        with pytest.raises(ValueError, match="foo"):
            run_passes(decoder_path, [_Failing()])

        logger.exception.assert_called_once_with(
            "Pass %d/%d (%s) failed", 1, 1, "_Failing"
        )

    def test_data_fields_are_untouched_without_input_maps(self):
        pass_def = AdaScale(inputs=_INPUTS)

        # Keeps re-iterable inputs re-iterable instead of wrapping in a generator
        assert _map_data_fields(pass_def, []) is pass_def


def _float_initializers(model: onnx.ModelProto) -> dict[str, np.ndarray]:
    return {
        init.name: numpy_helper.to_array(init)
        for init in model.graph.initializer
        if init.data_type == onnx.TensorProto.FLOAT
    }


_CALIBRATE_AND_EXPORT = [ComputeEncodings(_TOKEN_IDS), ExportQDQ()]
_QUANTIZE = [QuantSimInit(), *_CALIBRATE_AND_EXPORT]


class TestRunPassesIntegration:
    """Runs the real pass chain over a decoder from the shared test fixtures."""

    @pytest.mark.parametrize(
        "passes",
        [
            pytest.param(_QUANTIZE, id="quantize_only"),
            pytest.param([SpinQuant(), *_QUANTIZE], id="spinquant"),
            pytest.param(
                [
                    QuantSimInit(),
                    ConfigureLLM(backbone_weight_type="int4"),
                    *_CALIBRATE_AND_EXPORT,
                ],
                id="configure_llm",
            ),
            pytest.param(
                [
                    QuantSimInit(),
                    SeqMSE(_TOKEN_IDS, num_candidates=2),
                    *_CALIBRATE_AND_EXPORT,
                ],
                id="seq_mse",
            ),
            pytest.param(
                [
                    QuantSimInit(),
                    AdaScale(_TOKEN_IDS, num_iterations=2),
                    *_CALIBRATE_AND_EXPORT,
                ],
                id="adascale",
            ),
            pytest.param(
                [
                    SpinQuant(),
                    QuantSimInit(),
                    ConfigureLLM(backbone_weight_type="int4"),
                    *_CALIBRATE_AND_EXPORT,
                ],
                id="model_pass_then_sim_pass",
            ),
        ],
    )
    def test_produces_runnable_qdq_model(self, decoder_path, topology, passes):
        quantized = run_passes(decoder_path, passes, topology)

        onnx.checker.check_model(quantized, full_check=True)
        # Counts are not compared: int32 bias export adds unpaired DequantizeLinears,
        # and prequantized constants drop QuantizeLinears.
        op_types = [node.op_type for node in quantized.graph.node]
        assert op_types.count("QuantizeLinear") > 0
        assert op_types.count("DequantizeLinear") > 0

        session = ort.InferenceSession(
            quantized.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        (logits,) = session.run(None, _TOKEN_IDS[0])
        assert logits.shape == (_B, _SEQ, _VOCAB)
        assert np.isfinite(logits).all()

    def test_quantizes_to_int8_by_default(self, decoder_path):
        quantized = run_passes(decoder_path, _QUANTIZE)

        assert isinstance(quantized, onnx.ModelProto)
        # Params export signed and activations unsigned, both 8-bit.
        zero_point_types = {
            init.data_type
            for init in quantized.graph.initializer
            if init.name.endswith("_zero_point")
        }
        assert zero_point_types == {onnx.TensorProto.INT8, onnx.TensorProto.UINT8}

    def test_model_pass_executes_before_quantsim(self, decoder_path, topology):
        """SpinQuant rotates float weights, so the exported weights must differ."""
        baseline = run_passes(decoder_path, _QUANTIZE)
        rotated = run_passes(decoder_path, [SpinQuant(), *_QUANTIZE], topology)

        baseline_weights = _float_initializers(baseline)
        rotated_weights = _float_initializers(rotated)
        assert baseline_weights.keys() == rotated_weights.keys()
        assert any(
            not np.array_equal(weight, rotated_weights[name])
            for name, weight in baseline_weights.items()
        )

    def test_sim_pass_precision_reaches_export(self, decoder_path, topology):
        """ConfigureLLM runs on the sim, so its int4 weights must survive export."""
        quantized = run_passes(
            decoder_path,
            [
                QuantSimInit(),
                ConfigureLLM(backbone_weight_type="int4"),
                *_CALIBRATE_AND_EXPORT,
            ],
            topology,
        )

        zero_point_types = {
            init.data_type
            for init in quantized.graph.initializer
            if init.name.endswith("_zero_point")
        }
        assert onnx.TensorProto.INT4 in zero_point_types

    def test_returns_sim_when_export_is_omitted(self, decoder_path):
        sim = run_passes(decoder_path, [QuantSimInit(), ComputeEncodings(_TOKEN_IDS)])

        assert isinstance(sim, QuantizationSimModel)


@pytest.fixture(scope="module", name="kv_decoder")
def exported_kv_decoder(tmp_path_factory):
    """``(path, topology)`` of a decoder with ``past_key_<i>_in`` / ``past_value_<i>_in`` inputs."""
    torch.manual_seed(0)
    model = sha_gqa_decoder()
    path = tmp_path_factory.mktemp("kv_decoder") / "decoder.onnx"
    onnx.save(model, str(path))
    return str(path), analyze_llm_topology(model, "llama")


def _kv_sample(path: str, filled: bool) -> dict[str, np.ndarray]:
    """A sample for the decoder, with random KV cache or all-zero KV cache, which counts as
    empty. The export's past length is static, so the cache can't be zero-size."""
    rng = np.random.default_rng(0)
    sample = {}
    for value in onnx.load(path).graph.input:
        shape = [dim.dim_value for dim in value.type.tensor_type.shape.dim]
        if value.name == "input_ids":
            sample[value.name] = rng.integers(0, 16, shape).astype(np.int64)
        elif value.name.startswith("past_") and not filled:
            sample[value.name] = np.zeros(shape, dtype=np.float32)
        else:
            sample[value.name] = rng.standard_normal(shape).astype(np.float32)
    return sample


class TestRunPassesKVCache:
    """SpinQuant R2/R3 rotate the KV cache, so later data passes reject KV cache filled by the
    original model."""

    @pytest.mark.parametrize(
        "pass_builder",
        [
            pytest.param(
                lambda inputs: [ComputeEncodings(inputs)], id="compute_encodings"
            ),
            pytest.param(
                lambda inputs: [
                    AdaScale(inputs, num_iterations=1),
                    ComputeEncodings(inputs),
                ],
                id="adascale",
            ),
        ],
    )
    @pytest.mark.parametrize("filled", [True, False], ids=["filled_kv", "empty_kv"])
    @pytest.mark.parametrize(
        "flags",
        [
            pytest.param({}, id="r1"),
            pytest.param({"enable_r2": True}, id="r1_r2"),
            pytest.param({"enable_r1": False, "enable_r3": True}, id="r3"),
        ],
    )
    def test_raises_if_rotated_kv_cache_is_filled(
        self, kv_decoder, flags, filled, pass_builder
    ):
        path, topology = kv_decoder
        passes = [
            SpinQuant(**flags),
            QuantSimInit(),
            *pass_builder([_kv_sample(path, filled)]),
        ]

        if filled and (flags.get("enable_r2") or flags.get("enable_r3")):
            with pytest.raises(
                ValueError, match=r"'past_(key|value)_\d_in' must be empty"
            ):
                run_passes(path, passes, topology)
        else:
            assert isinstance(run_passes(path, passes, topology), QuantizationSimModel)


class TestSpinQuantInputMap:
    """SpinQuant returns an input map only if it rotates the KV cache. The map rejects samples
    whose rotated KV cache is filled, since that data came from the unrotated model."""

    def test_returns_no_input_map_without_kv_rotation(self, kv_decoder):
        path, topology = kv_decoder
        _, input_map = SpinQuant(enable_r1=True).apply(onnx.load(path), topology)

        assert input_map is None

    @pytest.mark.parametrize(
        "flags, rotated, unrotated",
        [
            pytest.param({"enable_r2": True}, "past_value", "past_key", id="r2"),
            pytest.param(
                {"enable_r1": False, "enable_r3": True},
                "past_key",
                "past_value",
                id="r3",
            ),
        ],
    )
    def test_input_map_rejects_only_filled_rotated_kv(
        self, kv_decoder, flags, rotated, unrotated
    ):
        path, topology = kv_decoder
        _, input_map = SpinQuant(**flags).apply(onnx.load(path), topology)
        empty = _kv_sample(path, filled=False)
        filled = _kv_sample(path, filled=True)

        # All-zero and zero-size KV cache count as empty, so the sample passes through as is.
        assert input_map(empty) is empty
        zero_size = {
            name: np.zeros(0, np.float32) if name.startswith("past_") else value
            for name, value in filled.items()
        }
        assert input_map(zero_size) is zero_size

        # Filled KV cache the rotation doesn't touch is still valid.
        unrotated_filled = {
            **empty,
            **{name: v for name, v in filled.items() if name.startswith(unrotated)},
        }
        assert input_map(unrotated_filled) is unrotated_filled

        rotated_filled = {**empty, f"{rotated}_1_in": filled[f"{rotated}_1_in"]}
        with pytest.raises(ValueError, match=f"'{rotated}_1_in' must be empty"):
            input_map(rotated_filled)
