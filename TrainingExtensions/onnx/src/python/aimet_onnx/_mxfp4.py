# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

"""
One-shot numpy MXFP4 quantization of weights.

MXFP4 (OCP microscaling FP4) stores float4e2m1 elements that share one power-of-two
(float8e8m0) scale per block. aimet-onnx applies it to weights once, on the host, instead
of through a QcQuantizeOp kernel. Mirrors aimet-torch's ``set_weight_quantizer_to_mxfp4_int8``.
"""

from __future__ import annotations

from typing import Iterator

import ml_dtypes
import numpy as np

from aimet_onnx._encoding import _MXFP4Encoding, _NVFP4Encoding

# Largest e2m1 magnitude is 6.0 = 1.5 * 2**_E2M1_EMAX
_E2M1_MAX = 6.0
_E2M1_EMAX = 2

# float8e8m0 represents 2**-127 to 2**127
_E8M0_MIN_EXPONENT = -127
_E8M0_MAX_EXPONENT = 127

# Max number of elements processed at once, to bound peak memory on large weights
_CHUNK_NUMEL = 1 << 24

_SUPPORTED_DTYPES = (
    np.dtype(np.float16),
    np.dtype(np.float32),
    np.dtype(np.float64),
    np.dtype(ml_dtypes.bfloat16),
)


def snap_to_mxfp4(
    tensor: np.ndarray,
    channel_axis: int,
    block_axis: int,
    block_size: int = 32,
) -> tuple[_MXFP4Encoding, np.ndarray, int]:
    """
    Recover the MXFP4 encoding of ``tensor`` and snap it onto the MXFP4 grid.

    Each block's scale follows the OCP MX spec, ``2**(floor(log2(block_amax)) - 2)``,
    which is the scale an MXFP4 tensor was quantized with. A tensor that is already MXFP4
    is therefore returned unchanged, with its exact scales. Any other tensor is quantized
    to MXFP4. All-zero blocks get a scale of 1.

    Blocks span ``block_size`` elements along ``block_axis`` and every element of the axes
    other than ``channel_axis``. For example, a Conv weight ``(O, I, kH, kW)`` with
    ``channel_axis=0, block_axis=1`` has blocks of ``block_size * kH * kW`` elements.

    Args:
        tensor: float16, bfloat16, float32, or float64 tensor
        channel_axis: Axis with one set of scales per element (e.g. output channels)
        block_axis: Axis split into blocks of ``block_size`` (e.g. input channels)
        block_size: Number of elements per block along ``block_axis``

    Returns:
        Tuple of (encoding, tensor snapped onto the MXFP4 grid in the dtype of ``tensor``,
        number of elements that snapping changed). A count of 0 means ``tensor`` was
        already MXFP4.
    """
    channel_axis, block_axis = _normalize_axes(
        tensor, channel_axis, block_axis, block_size
    )
    work_dtype = _work_dtype(tensor)

    scale = np.empty(
        _scale_shape(tensor.shape, channel_axis, block_axis, block_size),
        dtype=np.float32,
    )
    snapped = np.empty_like(tensor)
    num_changed = 0

    for index in _channel_chunks(tensor.shape, channel_axis):
        x = _to_blocks(tensor[index].astype(work_dtype), block_axis, block_size)
        reduce_axes = tuple(
            axis
            for axis in range(x.ndim)
            if axis not in (block_axis, _blocked_axis(channel_axis, block_axis))
        )
        amax = np.abs(x).max(axis=reduce_axes, keepdims=True)
        if not np.all(np.isfinite(amax)):
            raise ValueError(
                "Cannot quantize a tensor with inf or NaN values to MXFP4."
            )

        chunk_scale = _ocp_scale(amax)
        chunk_snapped = _quantize_dequantize_blocks(x, chunk_scale)
        chunk_snapped = chunk_snapped.reshape(snapped[index].shape)

        scale[index] = chunk_scale.reshape(scale[index].shape)
        snapped[index] = chunk_snapped.astype(tensor.dtype)
        num_changed += int(np.count_nonzero(snapped[index] != tensor[index]))

    encoding = _MXFP4Encoding(
        scale,
        channel_axis=channel_axis,
        block_axis=block_axis,
        block_size=block_size,
    )
    return encoding, snapped, num_changed


def _quantize_dequantize_fp4(
    tensor: np.ndarray, encoding: _MXFP4Encoding | _NVFP4Encoding
) -> np.ndarray:
    """
    Quantize-dequantize ``tensor`` with an existing blockwise FP4 encoding. MXFP4 and NVFP4
    share this element math; only their block scales differ. Use the encoding's
    ``quantize_dequantize`` method instead of calling this directly.

    Args:
        tensor: float16, bfloat16, float32, or float64 tensor
        encoding: MXFP4 or NVFP4 encoding with integer channel/block axes

    Returns:
        Quantize-dequantized tensor in the dtype of ``tensor``
    """
    if not isinstance(encoding.channel_axis, int) or not isinstance(
        encoding.block_axis, int
    ):
        raise ValueError(
            "MXFP4 encoding must have integer channel_axis and block_axis to be applied; "
            f"got channel_axis={encoding.channel_axis}, block_axis={encoding.block_axis}."
        )

    channel_axis, block_axis = _normalize_axes(
        tensor, encoding.channel_axis, encoding.block_axis, encoding.block_size
    )
    expected_shape = _scale_shape(
        tensor.shape, channel_axis, block_axis, encoding.block_size
    )
    if encoding.scale.shape != expected_shape:
        raise ValueError(
            f"MXFP4 scale of shape {encoding.scale.shape} doesn't match tensor of shape "
            f"{tensor.shape}; expected scale shape {expected_shape}."
        )

    work_dtype = _work_dtype(tensor)
    scale = encoding.scale.astype(work_dtype)
    out = np.empty_like(tensor)

    for index in _channel_chunks(tensor.shape, channel_axis):
        chunk = tensor[index].astype(work_dtype)
        if not np.all(np.isfinite(chunk)):
            raise ValueError(
                "Cannot quantize a tensor with inf or NaN values to MXFP4."
            )
        x = _to_blocks(chunk, block_axis, encoding.block_size)
        s = _to_blocks(scale[index], block_axis, 1)
        out[index] = (
            _quantize_dequantize_blocks(x, s).reshape(chunk.shape).astype(tensor.dtype)
        )

    return out


def exact_int_grid_step(
    tensor: np.ndarray, encoding: _MXFP4Encoding, qmin: int, qmax: int
) -> tuple[np.ndarray, np.ndarray]:
    """
    Per-channel step of the coarsest integer grid holding an MXFP4 tensor exactly.

    In units of the half-step of its finest nonzero block, every value of an MXFP4 channel
    is an integer: ``m * 2**(k_b - k_min)`` with ``m`` in {0, 1, 2, 3, 4, 6, 8, 12}. The
    coarsest exact grid step is that unit times the gcd of those integers, and the channel
    fits a ``[qmin, qmax]`` grid if its extreme values do. With qmax=127, that typically
    means the channel's block scales span at most 3 octaves.

    Args:
        tensor: Tensor already on the MXFP4 grid of ``encoding``
        encoding: MXFP4 encoding of ``tensor``, with integer axes
        qmin: Smallest integer of the target grid
        qmax: Largest integer of the target grid

    Returns:
        Tuple of (grid step per channel, whether the channel fits ``[qmin, qmax]``), both of
        shape ``(num_channels,)``. Steps of channels that don't fit are meaningless.
    """
    channel_axis, block_axis = _normalize_axes(
        tensor, encoding.channel_axis, encoding.block_axis, encoding.block_size
    )
    num_channels = tensor.shape[channel_axis]
    step = np.zeros(num_channels, dtype=np.float64)
    fits = np.zeros(num_channels, dtype=bool)

    for index in _channel_chunks(tensor.shape, channel_axis):
        chunk = tensor[index].astype(np.float64)
        start = index[channel_axis].start
        channels = slice(start, start + chunk.shape[channel_axis])

        # Half-step of the finest nonzero block of each channel
        x = _to_blocks(chunk, block_axis, encoding.block_size)
        reduce_axes = tuple(
            axis
            for axis in range(x.ndim)
            if axis not in (block_axis, _blocked_axis(channel_axis, block_axis))
        )
        block_scale = encoding.scale[index]
        nonzero = (
            np.abs(x).max(axis=reduce_axes, keepdims=True).reshape(block_scale.shape)
            > 0
        )
        block_scale = np.where(nonzero, block_scale, np.inf)
        block_scale = np.moveaxis(block_scale, channel_axis, 0)
        unit = block_scale.reshape(block_scale.shape[0], -1).min(axis=1) / 2
        has_values = np.isfinite(unit)

        # Values as integers in units of `unit`. Ratios beyond 2**40 can't fit any integer
        # grid of practical width, and would overflow int64.
        rows = np.moveaxis(chunk, channel_axis, 0).reshape(len(unit), -1)
        ratio = rows / np.where(has_values, unit, 1.0)[:, None]
        exact = np.all(ratio == np.rint(ratio), axis=1) & (
            np.max(np.abs(ratio), axis=1, initial=0) < 2.0**40
        )
        ints = np.where(exact[:, None], np.rint(ratio), 0).astype(np.int64)

        gcd, grid_fits = _coarsest_int_grid(ints, qmin, qmax)
        chunk_fits = has_values & exact & grid_fits

        step[channels] = np.where(
            chunk_fits, np.where(has_values, unit, 0.0) * gcd, 0.0
        )
        fits[channels] = chunk_fits

    return step, fits


def _coarsest_int_grid(
    ints: np.ndarray, qmin: int, qmax: int
) -> tuple[np.ndarray, np.ndarray]:
    """
    Coarsest integer grid holding each row of ``ints`` exactly.

    Args:
        ints: int64 array of shape (num_channels, n)
        qmin: Smallest integer of the target grid
        qmax: Largest integer of the target grid

    Returns:
        Tuple of (gcd of each row, whether the row divided by its gcd is within
        ``[qmin, qmax]``). All-zero rows have gcd 0 and don't fit.
    """
    gcd = np.gcd.reduce(np.abs(ints), axis=1)
    safe_gcd = np.maximum(gcd, 1)
    fits = (
        (gcd > 0)
        & (np.max(ints, axis=1, initial=0) // safe_gcd <= qmax)
        & (np.min(ints, axis=1, initial=0) // safe_gcd >= qmin)
    )
    return gcd, fits


def _normalize_axes(
    tensor: np.ndarray, channel_axis: int, block_axis: int, block_size: int
) -> tuple[int, int]:
    if tensor.dtype not in _SUPPORTED_DTYPES:
        raise TypeError(
            "MXFP4 quantization supports float16, bfloat16, float32, and float64 "
            f"tensors; got {tensor.dtype}."
        )

    ndim = tensor.ndim
    if not -ndim <= channel_axis < ndim or not -ndim <= block_axis < ndim:
        raise ValueError(
            f"channel_axis={channel_axis} and block_axis={block_axis} must be valid axes "
            f"of a tensor of shape {tensor.shape}."
        )

    channel_axis %= ndim
    block_axis %= ndim

    if channel_axis == block_axis:
        raise ValueError(
            f"channel_axis and block_axis must differ; both are {channel_axis}."
        )

    if block_size <= 0 or tensor.shape[block_axis] % block_size != 0:
        raise ValueError(
            f"Tensor of shape {tensor.shape} can't be split into blocks of {block_size} "
            f"along axis {block_axis}."
        )

    return channel_axis, block_axis


def _work_dtype(tensor: np.ndarray) -> type:
    # float32 holds every float16/bfloat16 value exactly. float64 stays float64 so that a
    # block absmax just under a power of two doesn't round up to it and shift the scale.
    return np.float64 if tensor.dtype == np.float64 else np.float32


def _scale_shape(
    shape: tuple[int, ...], channel_axis: int, block_axis: int, block_size: int
) -> tuple[int, ...]:
    return tuple(
        dim if axis == channel_axis else dim // block_size if axis == block_axis else 1
        for axis, dim in enumerate(shape)
    )


def _to_blocks(x: np.ndarray, block_axis: int, block_size: int) -> np.ndarray:
    """Split ``block_axis`` into (num_blocks, block_size)."""
    shape = x.shape
    return x.reshape(
        shape[:block_axis]
        + (shape[block_axis] // block_size, block_size)
        + shape[block_axis + 1 :]
    )


def _blocked_axis(axis: int, block_axis: int) -> int:
    """Position of ``axis`` once ``block_axis`` has been split into two axes."""
    return axis + 1 if axis > block_axis else axis


def _channel_chunks(
    shape: tuple[int, ...], channel_axis: int
) -> Iterator[tuple[slice, ...]]:
    """Index slices covering the tensor in chunks of whole channels."""
    num_channels = shape[channel_axis]
    channel_numel = int(np.prod(shape)) // max(num_channels, 1)
    step = max(1, _CHUNK_NUMEL // max(channel_numel, 1))

    for start in range(0, num_channels, step):
        index = [slice(None)] * len(shape)
        index[channel_axis] = slice(start, start + step)
        yield tuple(index)


def _ocp_scale(amax: np.ndarray) -> np.ndarray:
    """
    OCP MX scale for each block absmax: 2**(floor(log2(amax)) - emax(e2m1)).

    frexp gives amax = mantissa * 2**exponent with mantissa in [0.5, 1), so the exponent
    is exact; floor(log2(amax)) == exponent - 1. Zero blocks get a scale of 1.
    """
    _, exponent = np.frexp(amax)
    exponent = np.clip(
        exponent - 1 - _E2M1_EMAX, _E8M0_MIN_EXPONENT, _E8M0_MAX_EXPONENT
    )
    scale = np.ldexp(np.float32(1), exponent).astype(np.float32)
    return np.where(amax > 0, scale, np.float32(1))


def _quantize_dequantize_blocks(x: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Round ``x / scale`` to the nearest e2m1 value (ties to even) and rescale."""
    q = np.clip(x / scale, -_E2M1_MAX, _E2M1_MAX)
    q = q.astype(ml_dtypes.float4_e2m1fn).astype(x.dtype)
    return q * scale
