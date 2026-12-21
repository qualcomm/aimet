# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

"""Utilities for configuring AIMET-ONNX. Borrowed from AI Hub Models."""

import numpy as np
import onnx_ir
import torch

from aimet_onnx.defs import QSpec
from aimet_onnx.quantsim import QuantizationSimModel

from GenAILab.bench.precision import (
    Granularity,
    WeightPrecision,
    float16,
    float32,
)
from GenAILab.qai_hub_lm.backends.onnx.ort_allocator import (
    torch_allocator_cuda_options,
    use_torch_cuda_allocator,
)


def weight_precision_to_qspec(precision: WeightPrecision) -> QSpec:
    """Convert a GenAILab weight precision into an AIMET-ONNX ``QSpec``."""
    if precision.is_float:
        return QSpec.per_tensor(precision.qtype)

    if precision.granularity == Granularity.PCQ:
        return QSpec.per_channel(precision.qtype)

    assert precision.block_size is not None
    if precision.granularity == Granularity.BQ:
        return QSpec.blockwise(
            precision.qtype,
            block_size=precision.block_size,
            symmetric=True,
        )

    if precision.granularity == Granularity.LPBQ:
        return QSpec.lpbq(
            precision.qtype,
            block_size=precision.block_size,
        )

    raise ValueError(f"Unsupported weight granularity: {precision.granularity}")


def quantize_embedding_weights(embedding: torch.nn.Module, n_bits: int):
    """Quantize embedding weights in-place using per-tensor asymmetric quantization.

    Derives scale and offset from the min/max of the weight tensor, quantizes
    to ``n_bits`` integers, then dequantizes back to a regular float tensor.
    The math runs in float32 so low-precision weights (e.g. bfloat16, which
    cannot represent integers above 256 exactly) still land on the integer
    grid; the result is cast back to the original dtype.
    """
    orig_dtype = embedding.weight.dtype
    w = embedding.weight.data.float()
    qmin = -(2 ** (n_bits - 1))
    qmax = 2 ** (n_bits - 1) - 1
    w_min = w.min()
    w_max = w.max()
    scale = (w_max - w_min) / (qmax - qmin)
    offset = torch.round(w_min / scale) - qmin
    w_q = torch.clamp(torch.round(w / scale + offset), qmin, qmax)
    embedding.weight.data = ((w_q - offset) * scale).to(orig_dtype)


def get_ort_providers(
    device: torch.device,
) -> list[str | tuple[str, dict[str, int]]]:
    if device.type == "cuda" and use_torch_cuda_allocator():
        options = {} if device.index is None else {"device_id": device.index}
        options.update(torch_allocator_cuda_options(device.index))
        return [("CUDAExecutionProvider", options), "CPUExecutionProvider"]
    if device.type == "cuda":
        return (
            [
                ("CUDAExecutionProvider", {"device_id": device.index}),
                "CPUExecutionProvider",
            ]
            if device.index is not None
            else ["CUDAExecutionProvider", "CPUExecutionProvider"]
        )
    return ["CPUExecutionProvider"]


class AttributePatch:
    def __init__(self, obj, attr_name, new_value):
        self.obj = obj
        self.attr_name = attr_name
        self.new_value = new_value

    class _NullAttribute:
        pass

    def __enter__(self):
        self.old_value = getattr(self.obj, self.attr_name, self._NullAttribute())
        setattr(self.obj, self.attr_name, self.new_value)

    def __exit__(self, exc_type, exc_val, exc_tb):
        try:
            delattr(self.obj, self.attr_name)
        except AttributeError:
            pass

        if not hasattr(self.obj, self.attr_name) and not isinstance(
            self.old_value, self._NullAttribute
        ):
            setattr(self.obj, self.attr_name, self.old_value)


def _remove_activation_quantizers(quantsim_model: QuantizationSimModel):
    for op_name, qc_op in quantsim_model.qc_quantize_op_dict.items():
        if op_name in quantsim_model.activation_names:
            qc_op.reset_encoding_stats()
            qc_op.enabled = False


def _disable_float_quantizers(sim: QuantizationSimModel):
    for quantizer in sim.qc_quantize_op_dict.values():
        if quantizer.precision() in (float16, float32):
            quantizer.enabled = False


def _remove_disabled_quantizers(sim: QuantizationSimModel):
    """Remove ``sim``'s disabled quantizer nodes; call once quantization is complete."""
    model = onnx_ir.from_proto(sim.model.model)
    removable = set()
    for node in model.graph.all_nodes():
        if node.op_type != "QcQuantizeOp" or node.inputs[0] is None:
            continue
        quantizer = sim.qc_quantize_op_dict.get(node.inputs[0].name)
        if (
            quantizer is not None
            and not quantizer.enabled
            # Removing it would undo aimet's "<name>_updated" output rename.
            and not node.outputs[0].is_graph_output()
        ):
            removable.add(node.name)
    if not removable:
        return
    # pylint: disable=protected-access
    sim._remove_quantizers(model, removable)
    sim._reset_model(onnx_ir.to_proto(model))
    sim._rebuild_session()


def _disable_position_cast_quantizers(
    sim: QuantizationSimModel, position_input: str = "position_ids"
) -> list[str]:
    """Disable the output quantizer of each Cast that turns position ids into floats.

    aimet-onnx quantizes every int -> float Cast output regardless of config. For
    the RoPE position Cast that calibrates the positions themselves, and since
    calibration only runs prompts, every decoded position past the prompt is
    clamped to the last prompt position, freezing RoPE for all generated tokens.

    Walks forward from ``position_input`` through integer tensors only (Unsqueeze,
    Reshape, int -> int Casts, ...), so float tensors merely shaped by the
    positions (e.g. an Expand of inv_freq) are left alone, and stops at each Cast
    out of the integer domain. Returns the names of the disabled quantizers.
    """
    consumers = {}
    for node in sim.model.model.graph.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node)

    def is_integer(name: str) -> bool:
        dtype = sim.activation_dtypes.get(name)
        return dtype is not None and np.dtype(dtype).kind in "biu"

    disabled = []
    frontier, seen = [position_input], {position_input}
    while frontier:
        for node in consumers.get(frontier.pop(), ()):
            if node.op_type == "Cast" and not is_integer(node.output[0]):
                quantizer = sim.qc_quantize_op_dict.get(node.output[0])
                if quantizer is not None and quantizer.enabled:
                    quantizer.enabled = False
                    disabled.append(node.output[0])
                continue
            for name in node.output:
                if name and name not in seen and is_integer(name):
                    seen.add(name)
                    frontier.append(name)
    return disabled
