# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

import ml_dtypes
import numpy as np
import pytest

from aimet_onnx import _mxfp4
from aimet_onnx._encoding import _NVFP4Encoding
from aimet_onnx._nvfp4 import exact_int_grid_step, snap_to_nvfp4

_DTYPES = [np.float32, np.float16, ml_dtypes.bfloat16, np.float64]

# (shape, channel_axis, block_axis) for Gemm/Conv [out, in] and MatMul [in, out] weights
_LAYOUTS = [
    ((24, 64), 0, 1),
    ((64, 24), 1, 0),
    ((8, 32, 3, 3), 0, 1),
    ((24, 64), -2, -1),
]


def _nvfp4_reference(
    w, channel_axis, block_axis, block_size=16, fp8_first=False, in_dtype=False
):
    """
    NVIDIA's NVFP4 recipe written out directly, in float32 as ModelOpt computes it.
    ``fp8_first`` dequantizes as ``(e2m1 * scale_q) * meta_scale`` instead of
    ``e2m1 * (scale_q * meta_scale)``, which rounds differently. ``in_dtype`` dequantizes in
    the dtype of ``w``, as aimet-torch does for float16/bfloat16 weights.

    Returns (tensor quantize-dequantized to NVFP4, scale_q, meta_scale), with scale_q of
    shape (num_channels, num_blocks).
    """
    x = np.moveaxis(w.astype(np.float32), (channel_axis, block_axis), (0, 1))
    num_channels, num_blocks = x.shape[0], x.shape[1] // block_size
    blocks = x.reshape(num_channels, num_blocks, block_size, -1).reshape(
        num_channels, num_blocks, -1
    )

    meta_scale = np.abs(x).max() / np.float32(6 * 448)
    amax = np.abs(blocks).max(axis=-1, keepdims=True)
    scale_q = np.clip(amax / (6 * meta_scale), 0, 448).astype(ml_dtypes.float8_e4m3fn)
    scale_q = np.where(amax == 0, 1, scale_q.astype(np.float32)).astype(np.float32)
    scale = scale_q * meta_scale
    if in_dtype:
        scale = scale.astype(w.dtype).astype(np.float32)

    with np.errstate(
        divide="ignore"
    ):  # A scale_q that underflows to 0 zeroes its block
        q = np.clip(blocks / scale, -6, 6).astype(ml_dtypes.float4_e2m1fn)
    q = q.astype(np.float32)
    out = (q * scale_q) * meta_scale if fp8_first else q * scale
    if in_dtype:
        out = (q.astype(w.dtype) * scale.astype(w.dtype)).astype(np.float32)
    out = np.moveaxis(out.reshape(x.shape), (0, 1), (channel_axis, block_axis))
    return out.astype(w.dtype), scale_q[..., 0], meta_scale


def _encoding_scale_q(encoding, channel_axis, block_axis):
    """scale_q of ``encoding`` as (num_channels, num_blocks)."""
    scale_q = np.moveaxis(encoding.scale_q, (channel_axis, block_axis), (0, 1))
    return scale_q.reshape(scale_q.shape[:2])


def _random_weight(shape, seed=0, decades=4):
    rng = np.random.default_rng(seed)
    # Spread magnitudes over several decades across channels
    magnitude = 10.0 ** rng.uniform(-decades, 0, (shape[0],) + (1,) * (len(shape) - 1))
    return (rng.standard_normal(shape) * magnitude).astype(np.float32)


def test_snap_to_nvfp4_hand_computed():
    """
    The block with the tensor's absmax, 1.5, gets scale_q = 448, so
    meta_scale = 1.5 / (6 * 448) and its block scale is 448 * meta_scale = 0.25. The
    all-zero block gets scale_q = 1.
    """
    values = np.array([6, -3, 1.5, -0.5, 0, 4, 2, 1] * 2) * 0.25
    w = np.stack([values, np.zeros(16)]).astype(np.float32)

    encoding, snapped, num_changed = snap_to_nvfp4(w, 0, 1)

    assert isinstance(encoding, _NVFP4Encoding)
    assert encoding.meta_scale == np.float32(1.5) / np.float32(6 * 448)
    np.testing.assert_array_equal(encoding.scale_q, [[448.0], [1.0]])
    np.testing.assert_allclose(encoding.scale, [[0.25], [encoding.meta_scale]])
    assert encoding.block_size == 16
    np.testing.assert_allclose(snapped, w, rtol=1e-6)
    assert num_changed == 0


@pytest.mark.parametrize("fp8_first", [False, True])
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("shape, channel_axis, block_axis", _LAYOUTS)
def test_snap_to_nvfp4_recovers_nvfp4_tensor(
    shape, channel_axis, block_axis, dtype, fp8_first
):
    """An NVFP4 tensor gets its exact FP8 scales back and no element changes."""
    w, scale_q, meta_scale = _nvfp4_reference(
        _random_weight(shape).astype(dtype),
        channel_axis,
        block_axis,
        fp8_first=fp8_first,
    )

    encoding, snapped, num_changed = snap_to_nvfp4(w, channel_axis, block_axis)

    assert num_changed == 0
    assert snapped.dtype == w.dtype
    np.testing.assert_array_equal(
        _encoding_scale_q(encoding, channel_axis, block_axis), scale_q
    )
    rtol = 4 * max(ml_dtypes.finfo(dtype).eps, np.finfo(np.float32).eps)
    np.testing.assert_allclose(encoding.meta_scale, meta_scale, rtol=rtol)


def test_snap_to_nvfp4_conv_blocks_span_kernel():
    w, _, _ = _nvfp4_reference(_random_weight((8, 32, 3, 3)), 0, 1)

    encoding, _, _ = snap_to_nvfp4(w, 0, 1)

    assert encoding.scale.shape == (8, 2, 1, 1)
    assert (encoding.channel_axis, encoding.block_axis) == (0, 1)


@pytest.mark.parametrize("dtype", [np.float32, ml_dtypes.bfloat16])
def test_snap_to_nvfp4_subnormal_fp8_scales(dtype):
    """
    Blocks whose magnitudes span 7 decades get subnormal FP8 scales. Some of their largest
    values are then 4 or 3 times their scale rather than 6, and they still reproduce.
    """
    rng = np.random.default_rng(0)
    magnitude = 10.0 ** rng.uniform(-7, 0, (64, 32, 1))
    w = (rng.standard_normal((64, 32, 16)) * magnitude).reshape(64, 512)
    w, scale_q, _ = _nvfp4_reference(w.astype(dtype), 0, 1)

    encoding, _, num_changed = snap_to_nvfp4(w, 0, 1)

    assert num_changed == 0
    # Blocks whose FP8 scale underflowed to 0 were quantized to zero, so they get scale_q 1
    np.testing.assert_array_equal(encoding.scale_q, np.where(scale_q == 0, 1, scale_q))
    assert np.any((0 < scale_q) & (scale_q < 2.0**-6))

    amax = np.abs(w.astype(np.float64)).reshape(64, 32, 16).max(axis=-1)
    block_max_value = np.rint(amax / encoding.scale)[amax > 0]
    assert {3.0, 4.0} <= set(block_max_value)


def test_snap_to_nvfp4_float16_subnormal_values():
    """
    float16 rounds values below 2**-14 to a fixed absolute step rather than a relative one,
    so blocks this small must still count as reproduced.
    """
    rng = np.random.default_rng(0)
    magnitude = 10.0 ** rng.uniform(-5, 0, (64, 32, 1))
    w = (rng.standard_normal((64, 32, 16)) * magnitude).reshape(64, 512)
    w, scale_q, _ = _nvfp4_reference(w.astype(np.float16), 0, 1, in_dtype=True)
    assert np.any((w != 0) & (np.abs(w) < 2.0**-14))

    encoding, _, num_changed = snap_to_nvfp4(w, 0, 1)

    assert num_changed == 0
    np.testing.assert_array_equal(encoding.scale_q, np.where(scale_q == 0, 1, scale_q))


def test_snap_to_nvfp4_quantizes_other_tensors():
    """A tensor that isn't NVFP4 is quantized to NVFP4, and snapping it again is a no-op."""
    w = _random_weight((24, 64))

    encoding, snapped, num_changed = snap_to_nvfp4(w, 0, 1)
    assert num_changed > 0.9 * w.size

    expected, scale_q, _ = _nvfp4_reference(w, 0, 1)
    np.testing.assert_array_equal(encoding.scale_q, scale_q)
    np.testing.assert_array_equal(snapped, expected)

    encoding_again, snapped_again, num_changed = snap_to_nvfp4(snapped, 0, 1)
    assert num_changed == 0
    np.testing.assert_array_equal(encoding_again.scale_q, encoding.scale_q)
    np.testing.assert_allclose(snapped_again, snapped, rtol=1e-6)


def test_snap_to_nvfp4_zero_tensor():
    encoding, snapped, num_changed = snap_to_nvfp4(np.zeros((2, 32), np.float32), 0, 1)

    assert encoding.meta_scale == 1
    np.testing.assert_array_equal(encoding.scale_q, np.ones((2, 2)))
    np.testing.assert_array_equal(snapped, 0)
    assert num_changed == 0


def test_snap_to_nvfp4_rounds_tiny_blocks_to_zero():
    """A block below the smallest FP8 scale gets it, and snaps to zero."""
    w = np.zeros((1, 32), np.float32)
    w[0, 0] = 448 * 6.0
    w[0, 16] = 1e-6

    encoding, snapped, num_changed = snap_to_nvfp4(w, 0, 1)

    np.testing.assert_array_equal(encoding.scale_q, [[448.0, 2.0**-9]])
    assert snapped[0, 16] == 0
    assert num_changed == 1


def test_snap_to_nvfp4_chunked_matches_unchunked(monkeypatch):
    w, _, _ = _nvfp4_reference(_random_weight((24, 64)), 0, 1)
    w[3] = _random_weight((1, 64), seed=1)  # one channel off the grid

    expected = snap_to_nvfp4(w, 0, 1)
    monkeypatch.setattr(_mxfp4, "_CHUNK_NUMEL", 3 * 64)
    encoding, snapped, num_changed = snap_to_nvfp4(w, 0, 1)

    assert encoding == expected[0]
    np.testing.assert_array_equal(snapped, expected[1])
    assert num_changed == expected[2] > 0


@pytest.mark.parametrize("shape, channel_axis, block_axis", _LAYOUTS)
def test_nvfp4_encoding_quantize_dequantize_matches_snap(
    shape, channel_axis, block_axis
):
    w = _random_weight(shape)
    encoding, snapped, _ = snap_to_nvfp4(w, channel_axis, block_axis)

    np.testing.assert_array_equal(encoding.quantize_dequantize(w), snapped)


@pytest.mark.parametrize("bad_value", [np.inf, -np.inf, np.nan])
def test_snap_to_nvfp4_rejects_non_finite(bad_value):
    w = _random_weight((4, 32))
    w[1, 3] = bad_value
    with pytest.raises(ValueError, match="inf or NaN"):
        snap_to_nvfp4(w, 0, 1)


def test_snap_to_nvfp4_rejects_out_of_range_tensor():
    """The meta scale is a float32, so float64 tensors beyond its range can't be NVFP4."""
    w = np.full((1, 16), 1e300)
    with pytest.raises(ValueError, match="outside the range"):
        snap_to_nvfp4(w, 0, 1)


@pytest.mark.parametrize(
    "tensor, channel_axis, block_axis, block_size, error",
    [
        (np.zeros((4, 32), np.int8), 0, 1, 16, TypeError),
        (np.zeros((4, 24), np.float32), 0, 1, 16, ValueError),
        (np.zeros((4, 32), np.float32), 1, 1, 16, ValueError),
    ],
    ids=["int_dtype", "indivisible", "same_axes"],
)
def test_snap_to_nvfp4_invalid_arguments(
    tensor, channel_axis, block_axis, block_size, error
):
    with pytest.raises(error):
        snap_to_nvfp4(tensor, channel_axis, block_axis, block_size)


def _assert_exact_grid(w, step, fits, channel_axis=0, qmin=-128, qmax=127):
    """Channels that fit are reproduced by the integer grid of their step."""
    rows = np.moveaxis(w.astype(np.float64), channel_axis, 0).reshape(
        w.shape[channel_axis], -1
    )
    ints = np.rint(rows[fits] / step[fits, None])
    assert np.all((qmin <= ints) & (ints <= qmax))
    np.testing.assert_allclose(ints * step[fits, None], rows[fits], rtol=1e-6)


def test_exact_int_grid_step_single_block_channels_fit():
    """A one-block channel's codes share its FP8 scale, so they fit in [-12, 12] * gcd."""
    w, _, _ = _nvfp4_reference(_random_weight((24, 16)), 0, 1)
    encoding, _, _ = snap_to_nvfp4(w, 0, 1)

    step, fits = exact_int_grid_step(w, encoding, -128, 127)

    assert fits.all()
    unit = np.float64(encoding.meta_scale) * 2.0**-10
    np.testing.assert_array_equal(step / unit, np.rint(step / unit))
    _assert_exact_grid(w, step, fits)


def test_exact_int_grid_step_shared_block_scales_fit():
    """Blocks with the same FP8 scale in a channel fit, whatever the channel width."""
    rng = np.random.default_rng(0)
    e2m1 = rng.choice([-6, -3, -1, 0, 0.5, 1.5, 2, 4], size=(8, 256))
    scale_q = rng.choice([1.0, 1.125, 448.0, 2.0**-9], size=(8, 1))
    scale_q[0] = 448.0  # NVIDIA's recipe gives the tensor's largest block scale_q = 448
    w = (e2m1 * scale_q * np.float32(0.01)).astype(np.float32)
    w[:, 0] = 6 * scale_q[:, 0] * np.float32(0.01)  # every block max at the same value
    encoding, _, num_changed = snap_to_nvfp4(w, 0, 1)
    assert num_changed == 0

    step, fits = exact_int_grid_step(w, encoding, -128, 127)

    assert fits.all()
    _assert_exact_grid(w, step, fits)


def test_exact_int_grid_step_wide_gaussian_channels_dont_fit():
    w, _, _ = _nvfp4_reference(_random_weight((16, 4096), decades=0), 0, 1)
    encoding, _, _ = snap_to_nvfp4(w, 0, 1)

    _, fits = exact_int_grid_step(w, encoding, -128, 127)

    assert not fits.any()


def test_exact_int_grid_step_requires_rounding_onto_grid():
    """
    A value moved by 5% keeps its e2m1 code but no longer rounds onto the grid of its
    channel, so that channel doesn't fit.
    """
    w, _, _ = _nvfp4_reference(_random_weight((4, 16)), 0, 1)
    encoding, _, _ = snap_to_nvfp4(w, 0, 1)
    w[1, np.argmax(np.abs(w[1]))] *= 1.05

    step, fits = exact_int_grid_step(w, encoding, -128, 127)

    np.testing.assert_array_equal(fits, [True, False, True, True])


def test_exact_int_grid_step_zero_channel_doesnt_fit():
    w, _, _ = _nvfp4_reference(_random_weight((3, 16)), 0, 1)
    w[2] = 0
    encoding, _, _ = snap_to_nvfp4(w, 0, 1)

    _, fits = exact_int_grid_step(w, encoding, -128, 127)

    np.testing.assert_array_equal(fits, [True, True, False])


def test_exact_int_grid_step_matmul_layout_and_chunking(monkeypatch):
    w, _, _ = _nvfp4_reference(_random_weight((16, 24)), 1, 0)
    encoding, _, _ = snap_to_nvfp4(w, 1, 0)
    expected = exact_int_grid_step(w, encoding, -128, 127)
    assert expected[1].all()

    monkeypatch.setattr(_mxfp4, "_CHUNK_NUMEL", 5 * 16)
    step, fits = exact_int_grid_step(w, encoding, -128, 127)

    np.testing.assert_array_equal(step, expected[0])
    np.testing.assert_array_equal(fits, expected[1])
    _assert_exact_grid(w, step, fits, channel_axis=1)
