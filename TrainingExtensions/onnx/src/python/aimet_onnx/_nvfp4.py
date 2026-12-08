# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

"""
One-shot numpy NVFP4 quantization of weights.

NVFP4 stores float4e2m1 elements in blocks of 16. Each block scale is a float8e4m3fn value
times one float32 scale for the whole tensor (the meta scale). As for MXFP4 (see
:mod:`aimet_onnx._mxfp4`), aimet-onnx applies it to weights once, on the host. Mirrors
aimet-torch's ``set_weight_quantizer_to_nvfp4_int8``.
"""

from __future__ import annotations

import ml_dtypes
import numpy as np

from aimet_onnx._encoding import _NVFP4Encoding, _round_to_float8e4m3fn
from aimet_onnx._mxfp4 import (
    _E2M1_MAX,
    _blocked_axis,
    _channel_chunks,
    _normalize_axes,
    _quantize_dequantize_blocks,
    _scale_shape,
    _to_blocks,
)

NVFP4_BLOCK_SIZE = 16

_FLOAT8E4M3FN_MAX = 448.0
_FLOAT8E4M3FN_MIN_SUBNORMAL = 2.0**-9

# e2m1 value of a block's largest element. It is 6 when the block's FP8 scale is normal.
# A subnormal FP8 scale has only 1 to 3 significant bits, which can leave it at 4 or 3.
_BLOCK_MAX_VALUES = (6.0, 4.0, 3.0)


def snap_to_nvfp4(
    tensor: np.ndarray,
    channel_axis: int,
    block_axis: int,
    block_size: int = NVFP4_BLOCK_SIZE,
) -> tuple[_NVFP4Encoding, np.ndarray, int]:
    """
    Recover the NVFP4 encoding of ``tensor`` and snap it onto the NVFP4 grid.

    Scales follow the rule an NVFP4 tensor is quantized with (NVIDIA's recipe):
    ``meta_scale = tensor_amax / (6 * 448)`` and, per block,
    ``scale_q = float8e4m3fn(block_amax / (6 * meta_scale))``. A tensor that is already
    NVFP4 therefore gets its own scales back. A block that doesn't reproduce is retried
    assuming its largest value is 4 or 3 times its scale, which happens when its FP8 scale
    is subnormal. All-zero blocks get ``scale_q = 1``.

    NVFP4 scales aren't powers of two, so NVFP4 values are rounded to the dtype of
    ``tensor``, and producers compute them in different orders. An element counts as
    changed only if snapping moves it by more than ``4 * max(eps(dtype), eps(float32))``
    relative to its value, plus two of the smallest subnormals of the dtype.

    Blocks span ``block_size`` elements along ``block_axis`` and every element of the axes
    other than ``channel_axis``, as for :func:`aimet_onnx._mxfp4.snap_to_mxfp4`.

    Args:
        tensor: float16, bfloat16, float32, or float64 tensor
        channel_axis: Axis with one set of scales per element (e.g. output channels)
        block_axis: Axis split into blocks of ``block_size`` (e.g. input channels)
        block_size: Number of elements per block along ``block_axis``

    Returns:
        Tuple of (encoding, tensor snapped onto the NVFP4 grid in the dtype of ``tensor``,
        number of elements that snapping changed). A count of 0 means ``tensor`` was
        already NVFP4.
    """
    channel_axis, block_axis = _normalize_axes(
        tensor, channel_axis, block_axis, block_size
    )
    rtol, atol = _rounding_tolerance(tensor.dtype)
    meta_scale = _meta_scale(tensor, channel_axis)

    scale = np.empty(
        _scale_shape(tensor.shape, channel_axis, block_axis, block_size),
        dtype=np.float32,
    )
    snapped = np.empty_like(tensor)
    num_changed = 0

    for index in _channel_chunks(tensor.shape, channel_axis):
        x = _to_blocks(tensor[index].astype(np.float64), block_axis, block_size)
        reduce_axes = tuple(
            axis
            for axis in range(x.ndim)
            if axis not in (block_axis, _blocked_axis(channel_axis, block_axis))
        )
        amax = np.abs(x).max(axis=reduce_axes, keepdims=True)

        args = (x, amax, reduce_axes, meta_scale, tensor.dtype, rtol, atol)
        chunk_scale, chunk_snapped, reproduced = _snap_assuming(
            _BLOCK_MAX_VALUES[0], *args
        )
        for block_max_value in _BLOCK_MAX_VALUES[1:]:
            if reproduced.all():
                break
            candidate_scale, candidate, close = _snap_assuming(block_max_value, *args)
            retry = ~reproduced & close
            chunk_scale = np.where(retry, candidate_scale, chunk_scale)
            chunk_snapped = np.where(retry, candidate, chunk_snapped)
            reproduced |= close

        scale[index] = chunk_scale.reshape(scale[index].shape)
        snapped[index] = chunk_snapped.reshape(snapped[index].shape).astype(
            tensor.dtype
        )
        num_changed += int(np.count_nonzero(~_is_close(chunk_snapped, x, rtol, atol)))

    encoding = _NVFP4Encoding(
        scale,
        meta_scale,
        channel_axis=channel_axis,
        block_axis=block_axis,
        block_size=block_size,
    )
    return encoding, snapped, num_changed


def _rounding_tolerance(dtype: np.dtype) -> tuple[float, float]:
    """
    Relative and absolute tolerance of "already NVFP4": a few roundings of ``dtype`` or
    float32. The absolute part covers subnormals of ``dtype``, whose rounding error is
    fixed rather than relative.
    """
    finfo = ml_dtypes.finfo(dtype)
    rtol = 4 * max(float(finfo.eps), float(np.finfo(np.float32).eps))
    atol = 2 * float(finfo.smallest_subnormal)
    return rtol, atol


def _meta_scale(tensor: np.ndarray, channel_axis: int) -> np.float32:
    """float32 meta scale, ``tensor_amax / (6 * 448)``. 1 for an all-zero tensor."""
    tensor_amax = 0.0
    for index in _channel_chunks(tensor.shape, channel_axis):
        chunk_amax = float(np.abs(tensor[index].astype(np.float64)).max(initial=0))
        if not np.isfinite(chunk_amax):
            raise ValueError(
                "Cannot quantize a tensor with inf or NaN values to NVFP4."
            )
        tensor_amax = max(tensor_amax, chunk_amax)

    if tensor_amax == 0:
        return np.float32(1)

    meta_scale = tensor_amax / (_E2M1_MAX * _FLOAT8E4M3FN_MAX)
    if meta_scale > float(np.finfo(np.float32).max) or np.float32(meta_scale) == 0:
        raise ValueError(
            f"Tensor absmax {tensor_amax} is outside the range of NVFP4, whose meta "
            "scale is a float32."
        )
    return np.float32(meta_scale)


def _snap_assuming(
    block_max_value: float,
    x: np.ndarray,
    amax: np.ndarray,
    reduce_axes: tuple[int, ...],
    meta_scale: np.float32,
    dtype: np.dtype,
    rtol: float,
    atol: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Snap blocks ``x`` assuming each one's largest value is ``block_max_value`` times its
    scale.

    Returns:
        Tuple of (block scales, snapped blocks in float64, whether each block reproduced)
    """
    block_scale = _block_scale(amax, block_max_value, meta_scale)
    blocks = _snap_blocks(x, block_scale, dtype)
    reproduced = _is_close(blocks, x, rtol, atol).all(axis=reduce_axes, keepdims=True)
    return block_scale, blocks, reproduced


def _block_scale(
    amax: np.ndarray, block_max_value: float, meta_scale: np.float32
) -> np.ndarray:
    """
    float32 block scale ``scale_q * meta_scale``, where ``scale_q`` is the float8e4m3fn
    value that maps ``amax`` to ``block_max_value``.
    """
    scale_q = _round_to_float8e4m3fn(amax / (block_max_value * np.float64(meta_scale)))
    # Nonzero blocks too small for any FP8 scale get the smallest one, so they round to
    # zero instead of dividing by zero
    scale_q = np.where(amax == 0, 1.0, np.maximum(scale_q, _FLOAT8E4M3FN_MIN_SUBNORMAL))
    # Multiply in float32, as onnx::DequantizeLinear of the FP8 scale does
    return scale_q.astype(np.float32) * meta_scale


def _snap_blocks(x: np.ndarray, scale: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """
    Snap float64 blocks ``x`` onto the e2m1 grid of float32 ``scale``, rounding the result
    to float32 (as onnx::DequantizeLinear computes it) and then to ``dtype``. Returns float64.
    """
    snapped = _quantize_dequantize_blocks(x, scale.astype(np.float64))
    if dtype != np.float64:
        # e2m1 values have 2 significant bits, so this float64 product is exact, and
        # rounding it to float32 is the float32 product
        snapped = snapped.astype(np.float32)
    return snapped.astype(dtype).astype(np.float64)


def _is_close(
    snapped: np.ndarray, x: np.ndarray, rtol: float, atol: float
) -> np.ndarray:
    return np.abs(snapped - x) <= rtol * np.abs(x) + atol
