# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

import os
from typing import Optional, List, Sequence, Any, Union
import onnx
from aimet_onnx.common.utils import AimetLogger
from aimet_onnx.llm_topology import LlmTopology

from .passes import Pass, ComputeEncodings, ExportQDQ

_logger = AimetLogger.get_area_logger(AimetLogger.LogAreas.PassRunner)


def run_passes(
    model: Union[str, os.PathLike],
    passes: List[Pass],
    topology: Optional[LlmTopology] = None,
) -> Any:
    """
    Runs the specified passes in order on model.

    Args:
        model: Path to the onnx model to quantize
        passes: List of all passes to apply to model
        topology (optional): LLM topology of model, required by some passes.
            Obtained with :func:`aimet_onnx.llm_topology.analyze_llm_topology`.

    Returns:
        Result of the final pass in passes

    """
    validate_passes(passes)

    if topology is None:
        topology_passes = [type(p).__name__ for p in passes if p.requires_topology]
        if topology_passes:
            raise RuntimeError(
                "The following passes require a topology, but none was "
                f"provided: {topology_passes}"
            )

    total = len(passes)

    target = onnx.load(model)
    for index, current_pass in enumerate(passes, start=1):
        pass_name = type(current_pass).__name__
        _logger.info("Running pass %d/%d: %s", index, total, pass_name)
        try:
            if current_pass.requires_topology:
                target = current_pass.apply(target, topology)
            else:
                target = current_pass.apply(target)
        except Exception:
            _logger.exception("Pass %d/%d (%s) failed", index, total, pass_name)
            raise

    _logger.info("Workflow completed: %d passes ran", total)
    return target


def validate_passes(passes: Sequence[Pass]):
    """Validate that each pass accepts the previous pass's output type."""
    for pass_def in passes:
        if not isinstance(pass_def, Pass):
            raise TypeError(f"Expected a Pass instance, got {type(pass_def).__name__}")

    previous_name = "workflow input"
    previous_output_type = onnx.ModelProto
    for current in passes:
        if not issubclass(previous_output_type, current.input_type):
            raise RuntimeError(
                f"Pass {type(current).__name__} expects "
                f"{current.input_type.__name__}, but {previous_name} produces "
                f"{previous_output_type.__name__}"
            )
        previous_name = f"pass {type(current).__name__}"
        previous_output_type = current.output_type

    is_calibrated = False

    for pass_def in passes:
        if isinstance(pass_def, ComputeEncodings):
            is_calibrated = True

        if isinstance(pass_def, ExportQDQ) and not is_calibrated:
            raise RuntimeError("ComputeEncodings pass is required before exporting")
