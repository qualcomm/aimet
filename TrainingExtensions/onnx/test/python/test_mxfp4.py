# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

import math

import ml_dtypes
import numpy as np
import pytest

from aimet_onnx import _mxfp4
from aimet_onnx._encoding import _MXFP4Encoding
from aimet_onnx._mxfp4 import snap_to_mxfp4

# Non-negative e2m1 values, in encoding order: odd indices have an odd mantissa bit
_E2M1_GRID = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])

_DTYPES = [np.float32, np.float16, ml_dtypes.bfloat16]

# (shape, channel_axis, block_axis) for Gemm/Conv [out, in] and MatMul [in, out] weights
_LAYOUTS = [
    ((24, 64), 0, 1),
    ((64, 24), 1, 0),
    ((8, 64, 3, 3), 0, 1),
    ((24, 64), -2, -1),
]


def _reference_snap(tensor, channel_axis, block_axis, block_size):
    """
    Brute-force MXFP4 reference, independent of the implementation: OCP scale from
    math.log2, then nearest e2m1 value with ties to the even encoding.
    """
    x = np.moveaxis(tensor.astype(np.float64), (channel_axis, block_axis), (0, 1))
    out = np.empty_like(x)
    num_channels, num_blocks = x.shape[0], x.shape[1] // block_size
    scale = np.empty((num_channels, num_blocks))

    for c in range(num_channels):
        for b in range(num_blocks):
            block = x[c, b * block_size : (b + 1) * block_size]
            amax = float(np.abs(block).max())
            s = 2.0 ** (math.floor(math.log2(amax)) - 2) if amax > 0 else 1.0
            scale[c, b] = s
            magnitude = np.minimum(np.abs(block) / s, 6.0)
            distance = np.abs(magnitude[..., None] - _E2M1_GRID)
            nearest = distance == distance.min(axis=-1, keepdims=True)
            # On a tie between two neighbours, prefer the even encoding index
            index = np.where(
                nearest[..., ::2].any(axis=-1) & (nearest.sum(-1) > 1),
                np.argmax(nearest & (np.arange(8) % 2 == 0), axis=-1),
                np.argmax(nearest, axis=-1),
            )
            out[c, b * block_size : (b + 1) * block_size] = (
                np.sign(block) * _E2M1_GRID[index] * s
            )

    return scale, np.moveaxis(out, (0, 1), (channel_axis, block_axis))


def _random_weight(shape, dtype, seed=0):
    rng = np.random.default_rng(seed)
    # Spread magnitudes over several decades across channels
    w = rng.standard_normal(shape) * 10.0 ** rng.uniform(
        -3, 1, (shape[0],) + (1,) * (len(shape) - 1)
    )
    return w.astype(dtype)


def test_snap_to_mxfp4_hand_computed():
    """
    amax 5.0 gives scale 2**(floor(log2(5)) - 2) = 1; 5.0 is a tie between 4 and 6 and
    rounds to the even encoding, 4. The all-zero block gets scale 1.
    """
    w = np.array([[0.3, -1.1, 2.6, 5.0], [0.0, 0.0, 0.0, 0.0]], dtype=np.float32)

    encoding, snapped, num_changed = snap_to_mxfp4(w, 0, 1, block_size=4)

    assert isinstance(encoding, _MXFP4Encoding)
    assert encoding.scale.dtype == np.float32
    np.testing.assert_array_equal(encoding.scale, [[1.0], [1.0]])
    np.testing.assert_array_equal(
        snapped, [[0.5, -1.0, 3.0, 4.0], [0.0, 0.0, 0.0, 0.0]]
    )
    assert num_changed == 4


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("shape, channel_axis, block_axis", _LAYOUTS)
@pytest.mark.parametrize("block_size", [2, 32])
def test_snap_to_mxfp4_matches_reference(
    dtype, shape, channel_axis, block_axis, block_size
):
    w = _random_weight(shape, dtype)
    w.reshape(-1)[:block_size] = 0  # include an all-zero block (in some layouts)

    encoding, snapped, num_changed = snap_to_mxfp4(
        w, channel_axis, block_axis, block_size
    )

    if len(shape) == 2:
        ref_scale, ref_snapped = _reference_snap(
            w, channel_axis, block_axis, block_size
        )
        ref_scale = ref_scale if channel_axis % 2 == 0 else ref_scale.T
        np.testing.assert_array_equal(encoding.scale, ref_scale)
        np.testing.assert_array_equal(snapped, ref_snapped.astype(dtype))

    assert snapped.dtype == w.dtype
    assert encoding.channel_axis == channel_axis % len(shape)
    assert encoding.block_axis == block_axis % len(shape)
    assert encoding.block_size == block_size
    assert num_changed == np.count_nonzero(snapped != w) > 0


def test_snap_to_mxfp4_conv_blocks_span_kernel():
    """A Conv block covers block_size input channels and the whole kernel window."""
    w = np.zeros((2, 4, 3, 3), dtype=np.float32)
    w[0, 1, 2, 2] = 20.0  # in block 0 of channel 0 (input channels 0-1)

    encoding, _, _ = snap_to_mxfp4(w, 0, 1, block_size=2)

    assert encoding.scale.shape == (2, 2, 1, 1)
    np.testing.assert_array_equal(encoding.scale[..., 0, 0], [[4.0, 1.0], [1.0, 1.0]])


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("shape, channel_axis, block_axis", _LAYOUTS)
def test_snap_to_mxfp4_recovers_mxfp4_tensor(dtype, shape, channel_axis, block_axis):
    """A tensor already on the MXFP4 grid comes back unchanged with its exact scales."""
    encoding, mxfp4_weight, _ = snap_to_mxfp4(
        _random_weight(shape, dtype), channel_axis, block_axis
    )

    recovered, snapped, num_changed = snap_to_mxfp4(
        mxfp4_weight, channel_axis, block_axis
    )

    assert num_changed == 0
    np.testing.assert_array_equal(snapped, mxfp4_weight)
    assert recovered == encoding


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("shape, channel_axis, block_axis", _LAYOUTS)
def test_mxfp4_encoding_quantize_dequantize_matches_snap(
    dtype, shape, channel_axis, block_axis
):
    w = _random_weight(shape, dtype)
    encoding, snapped, _ = snap_to_mxfp4(w, channel_axis, block_axis)

    out = encoding.quantize_dequantize(w)

    assert out.dtype == w.dtype
    np.testing.assert_array_equal(out, snapped)


def test_snap_to_mxfp4_clamps_scale_to_e8m0_range():
    """
    A block with absmax below 2**-125 would need a scale below 2**-127, which float8e8m0
    can't represent. As in the OCP spec, the scale clamps to 2**-127 and the block's values
    flush towards zero.
    """
    w = np.full((1, 32), 1e-40, dtype=np.float32)

    encoding, snapped, _ = snap_to_mxfp4(w, 0, 1)

    assert encoding.scale[0, 0] == np.float32(2.0**-127)
    np.testing.assert_array_equal(snapped, 0.0)


def test_snap_to_mxfp4_float64():
    """float64 is computed in float64: an absmax just under 4 must not round up to it."""
    w = np.zeros((1, 32))
    w[0, 0] = np.nextafter(4.0, 0.0)

    encoding, _, _ = snap_to_mxfp4(w, 0, 1)

    assert encoding.scale[0, 0] == 0.5


def test_snap_to_mxfp4_chunked_matches_unchunked(monkeypatch):
    w = _random_weight((24, 64), np.float32)
    expected = snap_to_mxfp4(w, 0, 1)

    monkeypatch.setattr(_mxfp4, "_CHUNK_NUMEL", 100)  # one channel per chunk
    encoding, snapped, num_changed = snap_to_mxfp4(w, 0, 1)
    assert encoding == expected[0]
    np.testing.assert_array_equal(snapped, expected[1])
    assert num_changed == expected[2]
    np.testing.assert_array_equal(encoding.quantize_dequantize(w), snapped)


@pytest.mark.parametrize(
    "tensor, channel_axis, block_axis, block_size, error",
    [
        (np.zeros((4, 48), np.float32), 0, 1, 32, ValueError),  # 48 % 32 != 0
        (np.zeros((4, 64), np.float32), 1, 1, 32, ValueError),  # same axis
        (np.zeros((4, 64), np.float32), 0, 2, 32, ValueError),  # axis out of range
        (np.zeros((4, 64), np.float32), 0, 1, 0, ValueError),  # bad block size
        (np.zeros((4, 64), np.int8), 0, 1, 32, TypeError),
    ],
)
def test_snap_to_mxfp4_invalid_arguments(
    tensor, channel_axis, block_axis, block_size, error
):
    with pytest.raises(error):
        snap_to_mxfp4(tensor, channel_axis, block_axis, block_size)


@pytest.mark.parametrize("bad_value", [np.inf, -np.inf, np.nan])
def test_mxfp4_rejects_non_finite(bad_value):
    w = np.ones((2, 32), dtype=np.float32)
    encoding, _, _ = snap_to_mxfp4(w, 0, 1)
    w[1, 3] = bad_value

    with pytest.raises(ValueError, match="inf or NaN"):
        snap_to_mxfp4(w, 0, 1)
    with pytest.raises(ValueError, match="inf or NaN"):
        encoding.quantize_dequantize(w)


def test_mxfp4_encoding_quantize_dequantize_rejects_mismatched_encoding():
    encoding, _, _ = snap_to_mxfp4(np.ones((2, 64), np.float32), 0, 1)

    with pytest.raises(ValueError, match="scale of shape"):
        encoding.quantize_dequantize(np.ones((4, 64), np.float32))

    auto = _MXFP4Encoding(
        encoding.scale, channel_axis="auto", block_axis=1, block_size=32
    )
    with pytest.raises(ValueError, match="integer channel_axis"):
        auto.quantize_dequantize(np.ones((2, 64), np.float32))


def _exact_grid(values, block_scales, qmin=-128, qmax=127):
    """One channel per row, two blocks of 4 per channel."""
    w = np.asarray(values, dtype=np.float32)
    encoding = _MXFP4Encoding(
        np.asarray(block_scales, dtype=np.float32),
        channel_axis=0,
        block_axis=1,
        block_size=4,
    )
    np.testing.assert_array_equal(encoding.quantize_dequantize(w), w)
    return _mxfp4.exact_int_grid_step(w, encoding, qmin, qmax)


def test_exact_int_grid_step():
    """
    Block scales 1 and 8 (3 octaves apart): in units of the finest half-step 0.5, the
    values are 1 and 6 * 8 / 0.5 = 96, which fit [-128, 127] with step 0.5.
    """
    step, fits = _exact_grid([[0.5, 1, 0, 0, 48, -8, 0, 0]], [[1, 8]])
    assert fits.tolist() == [True]
    np.testing.assert_array_equal(step, [0.5])


def test_exact_int_grid_step_coarsest_grid():
    """When every value is a multiple of a larger step, that coarser grid is used."""
    step, fits = _exact_grid([[2, 4, -6, 0, 32, 16, 0, 0]], [[1, 8]])
    assert fits.tolist() == [True]
    np.testing.assert_array_equal(step, [2.0])


@pytest.mark.parametrize(
    "values, block_scales, qmin, qmax",
    [
        ([[0.5, 0, 0, 0, 96, 0, 0, 0]], [[1, 16]], -128, 127),  # 4 octaves: 192 levels
        (
            [[0.5, 0, 0, 0, -64, 0, 0, 0]],
            [[1, 16]],
            -127,
            127,
        ),  # -128 doesn't fit strict
        ([[0, 0, 0, 0, 0, 0, 0, 0]], [[1, 1]], -128, 127),  # all-zero channel
    ],
    ids=["wide_spread", "strict_symmetric", "all_zero"],
)
def test_exact_int_grid_step_no_fit(values, block_scales, qmin, qmax):
    _, fits = _exact_grid(values, block_scales, qmin, qmax)
    assert fits.tolist() == [False]


def test_exact_int_grid_step_matmul_layout_and_chunking(monkeypatch):
    """Channels along axis 1 (MatMul [in, out]), processed one channel per chunk."""
    w = _random_weight((64, 24), np.float32)
    encoding, w_mxfp4, _ = snap_to_mxfp4(w.T.copy(), 0, 1)
    expected = _mxfp4.exact_int_grid_step(w_mxfp4, encoding, -128, 127)

    encoding_t, w_mxfp4_t, _ = snap_to_mxfp4(w, 1, 0)
    monkeypatch.setattr(_mxfp4, "_CHUNK_NUMEL", 64)
    step, fits = _mxfp4.exact_int_grid_step(w_mxfp4_t, encoding_t, -128, 127)

    np.testing.assert_array_equal(step, expected[0])
    np.testing.assert_array_equal(fits, expected[1])
