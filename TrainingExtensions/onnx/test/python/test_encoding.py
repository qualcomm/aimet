# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

from dataclasses import FrozenInstanceError

from pytest import approx
import pytest
import numpy as np
from aimet_onnx._encoding import (
    AffineEncoding,
    EncodingBase,
    LPBQEncoding,
    FloatEncoding,
    _MXFP4Encoding,
    _NVFP4Encoding,
    _float16,
    _bfloat16,
    _float4e2m1,
    _float8e4m3fn,
    _float8e5m2,
)
from aimet_onnx.common import libpymo, libquant_info
from aimet_onnx.common.defs import QuantScheme, qtype
from aimet_onnx.common.quantsim import create_encoding_from_min_max_for_precision
from aimet_onnx._encoding import _max_representable_value
from aimet_onnx.qc_quantize_op import OpMode, QcQuantizeOp, TensorQuantizerParams


@pytest.mark.parametrize("dtype", ["int8", "uint8"])
def test_affine_encoding_to_dict(dtype: str):
    unsigned, _ = dtype.split("int")

    e = AffineEncoding(
        scale=np.array(0.1, dtype=np.float32),
        offset=np.array(0, dtype=np.float32),
        dtype=dtype,
    )

    expected_scale = approx(0.1, rel=1e-6)
    if unsigned:
        expected_max = approx(25.5, rel=1e-6)
        expected_min = approx(0, rel=1e-6)
        expected_offset = 0
    else:
        expected_max = approx(12.7, rel=1e-6)
        expected_min = approx(-12.8, rel=1e-6)
        expected_offset = -128

    assert e.to_qnn_encoding_dict("0.6.1") == [
        {
            "max": expected_max,
            "min": expected_min,
            "scale": expected_scale,
            "offset": expected_offset,
            "bitwidth": 8,
            "dtype": "int",
            "is_symmetric": str(not unsigned),
        }
    ]
    assert e.to_qnn_encoding_dict("1.0.0") == {
        "dtype": "INT",
        "enc_type": "PER_TENSOR",
        "bw": 8,
        "is_sym": not unsigned,
        "scale": [expected_scale],
        "offset": [expected_offset],
    }
    assert e.to_qnn_encoding_dict("2.0.0") == {
        "output_dtype": dtype,
        "y_scale": expected_scale,
    }

    tf_encoding = e.to_TfEncoding()[0]
    assert tf_encoding.min == expected_min
    assert tf_encoding.max == expected_max
    assert tf_encoding.delta == expected_scale
    assert tf_encoding.offset == expected_offset
    assert tf_encoding.bw == 8


@pytest.mark.parametrize(
    "channel_axis, block_axis, block_size",
    [
        (None, None, None),
        (0, None, None),
        ("auto", None, None),
        (0, 1, 4),
        ("auto", "auto", 4),
    ],
)
@pytest.mark.parametrize("zero_point_shift", [0.0, 0.5])
@pytest.mark.parametrize("dtype", ["int8", "uint8"])
def test_affine_encoding_from_dict(
    dtype: str,
    zero_point_shift: float,
    channel_axis: int | None,
    block_axis: int | None,
    block_size: int | None,
):
    if channel_axis == block_axis == None:
        scale = np.array(0.01, dtype=np.float32)
        offset = np.array(0.0, dtype=np.int64)
    else:
        shape = (3, 2 * block_size) if block_axis is not None else (3,)
        numel = np.prod(shape)
        scale = np.arange(1, numel + 1, dtype=np.float32).reshape(shape) * 0.01
        offset = np.arange(numel, dtype=np.int64).reshape(shape)

    e = AffineEncoding(
        scale=scale,
        offset=offset + zero_point_shift,
        dtype=dtype,
        channel_axis=channel_axis,
        block_axis=block_axis,
        block_size=block_size,
    )

    assert e.to_unsigned() == e.to_signed().to_unsigned()
    assert e.to_signed() == e.to_unsigned().to_signed()

    if block_axis is None and zero_point_shift == 0.0:
        e2 = AffineEncoding.from_qnn_encoding_dict(e.to_qnn_encoding_dict("0.6.1"))
        assert AffineEncoding.is_equal(
            e.to_unsigned(),
            e2.to_unsigned(),
            # e2.channel_axis will be "auto" because 0.6.1 doesn't specify axis explicitly
            allow_auto_axis=not (channel_axis == block_axis == None),
        )
        assert e.to_qnn_encoding_dict("0.6.1") == [
            {
                name: approx(value, rel=1e-6) if isinstance(value, float) else value
                for name, value in enc.items()
            }
            for enc in e2.to_qnn_encoding_dict("0.6.1")
        ]

    e2 = AffineEncoding.from_qnn_encoding_dict(e.to_qnn_encoding_dict("1.0.0"))
    assert AffineEncoding.is_equal(
        e.to_unsigned(),
        e2.to_unsigned(),
        # e2.channel/block_axis will be "auto" because 1.0.0 doesn't specify axis explicitly
        allow_auto_axis=not (channel_axis == block_axis == None),
    )
    assert e.to_qnn_encoding_dict("1.0.0") == e2.to_qnn_encoding_dict("1.0.0")

    if "auto" in (channel_axis, block_axis):
        with pytest.raises(RuntimeError):
            e2 = AffineEncoding.from_qnn_encoding_dict(e.to_qnn_encoding_dict("2.0.0"))
    else:
        e2 = AffineEncoding.from_qnn_encoding_dict(e.to_qnn_encoding_dict("2.0.0"))
        assert AffineEncoding.is_equal(
            e.to_unsigned(),
            e2.to_unsigned(),
            # e2.channel_axis can be "auto" because
            # 2.0.0 doesn't specify channel_axis explicitly if block_axis is given
            allow_auto_axis=isinstance(block_axis, int),
        )
        assert e.to_qnn_encoding_dict("2.0.0") == e2.to_qnn_encoding_dict("2.0.0")


@pytest.mark.parametrize("compressed_bw, decompressed_bw", [(4, 8), (2, 8)])
@pytest.mark.parametrize("channel_axis, block_axis", [(0, 1), (1, 0)])
def test_lpbq_encoding_to_dict(
    channel_axis: int, block_axis: int, compressed_bw: int, decompressed_bw: int
):
    per_channel_float_scale = (
        np.arange(0.01, 0.11, 0.01, dtype=np.float64)
        .reshape(10, 1)
        .transpose((channel_axis, block_axis))
    )
    per_block_int_scale = np.random.randint(1, 16, (10, 10), dtype=np.int64)

    e = LPBQEncoding(
        per_channel_float_scale=per_channel_float_scale,
        per_block_int_scale=per_block_int_scale,
        dtype=f"int{compressed_bw}",
        channel_axis=channel_axis,
        block_axis=block_axis,
        block_size=32,
        decompressed_dtype=f"int{decompressed_bw}",
    )

    assert e.to_qnn_encoding_dict("1.0.0") == {
        "dtype": "INT",
        "enc_type": "LPBQ",
        "compressed_bw": compressed_bw,
        "bw": decompressed_bw,
        "block_size": 32,
        "scale": per_channel_float_scale.flatten().tolist(),
        "per_block_int_scale": per_block_int_scale.transpose((channel_axis, block_axis))
        .flatten()
        .tolist(),
        "offset": [-128] * 10,
        "is_sym": True,
    }

    # 1.0.0 encoding can't be fully reconstructed unless
    # input_shape, channel_axis, block_axis are provided
    e2 = LPBQEncoding.from_qnn_encoding_dict(
        e.to_qnn_encoding_dict("1.0.0"),
        input_shape=(10, 320) if channel_axis == 0 else (320, 10),
        default_channel_axis=channel_axis,
        default_block_axis=block_axis,
    )
    assert LPBQEncoding.is_equal(e, e2, allow_auto_axis=True)

    if decompressed_bw != compressed_bw * 2:
        with pytest.raises(RuntimeError):
            _ = e.to_qnn_encoding_dict("2.0.0")
        return

    assert e.to_qnn_encoding_dict("2.0.0") == {
        "output_dtype": f"int{compressed_bw}",
        "per_channel_float_scale": per_channel_float_scale.tolist(),
        "per_block_int_scale": per_block_int_scale.tolist(),
        "axis": block_axis,
        "block_size": 32,
    }

    e2 = LPBQEncoding.from_qnn_encoding_dict(e.to_qnn_encoding_dict("2.0.0"))
    assert LPBQEncoding.is_equal(e, e2, allow_auto_axis=True)


def test_float_encoding_to_dict():
    assert _float16.to_qnn_encoding_dict("0.6.1") == [
        {"bitwidth": 16, "dtype": "float"}
    ]
    assert _float16.to_qnn_encoding_dict("1.0.0") == {
        "dtype": "FLOAT",
        "bw": 16,
        "enc_type": "PER_TENSOR",
    }
    assert _float16.to_qnn_encoding_dict("2.0.0") == {}

    assert _float16 == FloatEncoding.from_qnn_encoding_dict(
        _float16.to_qnn_encoding_dict("0.6.1")
    )
    assert _float16 == FloatEncoding.from_qnn_encoding_dict(
        _float16.to_qnn_encoding_dict("1.0.0")
    )

    with pytest.raises(RuntimeError):
        _ = _bfloat16.to_qnn_encoding_dict("0.6.1")

    with pytest.raises(RuntimeError):
        _ = _bfloat16.to_qnn_encoding_dict("1.0.0")

    assert _bfloat16.to_qnn_encoding_dict("2.0.0") == {}


_FLOAT8_FORMATS = {"float8e4m3fn": _float8e4m3fn, "float8e5m2": _float8e5m2}


def _scaled(dtype: str, scale, **kwargs) -> FloatEncoding:
    """Build a scaled FloatEncoding for the named float8 format."""
    fmt = _FLOAT8_FORMATS[dtype]
    return FloatEncoding(
        exponent_bits=fmt.exponent_bits,
        mantissa_bits=fmt.mantissa_bits,
        finite=fmt.finite,
        unsigned_zero=fmt.unsigned_zero,
        scale=np.array(scale, dtype=np.float32),
        **kwargs,
    )


@pytest.mark.parametrize(
    "dtype, expected_max",
    [("float8e4m3fn", 448.0), ("float8e5m2", 57344.0)],
)
def test_float8_max_representable_matches_cpp(dtype: str, expected_max: float):
    """
    The common Python helper must agree with the C++ QuantizationType::Float derivation,
    which is the value the kernel actually uses.
    """
    precision = qtype.from_string(dtype)
    assert _FLOAT8_FORMATS[dtype].max_representable == expected_max

    quantizer = libpymo.BlockTensorQuantizer.createFloat(
        [1],
        precision.exponent_bits,
        precision.mantissa_bits,
        precision.finite,
        precision.unsigned_zero,
    )
    assert quantizer.getFloatSpec()["max_value"] == expected_max


@pytest.mark.parametrize("dtype", ["float8e4m3fn", "float8e5m2"])
def test_float8_encoding_dtype_and_bitwidth(dtype: str):
    """The format fields must round-trip to the ONNX dtype name."""
    e = _scaled(dtype, 0.5)
    assert e.dtype == dtype
    assert e.bitwidth == 8
    assert e.is_scaled


@pytest.mark.parametrize("dtype", ["float8e4m3fn", "float8e5m2"])
def test_float8_encoding_per_tensor(dtype: str):
    e = _scaled(dtype, 0.5)

    assert e.to_qnn_encoding_dict("2.0.0") == {
        "output_dtype": dtype,
        "y_scale": approx(0.5, rel=1e-6),
    }

    # The 0.6.1/1.0.0 QNN schemas cannot describe a scaled float grid.
    for version in ("0.6.1", "1.0.0"):
        with pytest.raises(RuntimeError):
            _ = e.to_qnn_encoding_dict(version)


def test_float8_encoding_per_channel():
    e = _scaled("float8e4m3fn", [[0.5], [0.25]], channel_axis=0)

    assert e.to_qnn_encoding_dict("2.0.0") == {
        "output_dtype": "float8e4m3fn",
        "y_scale": [approx(0.5, rel=1e-6), approx(0.25, rel=1e-6)],
        "axis": 0,
    }


def test_float8_encoding_blockwise():
    """
    Blockwise keeps the scale multi-dimensional and emits block_size, matching
    AffineEncoding._to_2_0_0. Flattening it would misdescribe the grid.
    """
    scale = np.arange(1, 7, dtype=np.float32).reshape(3, 2) / 8
    e = _scaled("float8e4m3fn", scale, channel_axis=0, block_axis=1, block_size=4)

    d = e.to_qnn_encoding_dict("2.0.0")
    assert d["output_dtype"] == "float8e4m3fn"
    assert d["axis"] == 1
    assert d["block_size"] == 4
    assert np.array(d["y_scale"]).shape == (3, 2)
    assert np.allclose(np.array(d["y_scale"]), scale)


def test_float8_encoding_blockwise_negative_axes_round_trip():
    scale = np.arange(1, 7, dtype=np.float32).reshape(3, 2) / 8
    encoding = _scaled(
        "float8e4m3fn",
        scale,
        channel_axis=-2,
        block_axis=-1,
        block_size=4,
    )

    encoding_dict = encoding.to_qnn_encoding_dict("2.0.0")
    assert encoding_dict["axis"] == -1
    loaded = FloatEncoding.from_qnn_encoding_dict(
        encoding_dict, default_channel_axis=-2
    )
    assert loaded == encoding


@pytest.mark.parametrize(
    "kwargs",
    [
        {"channel_axis": "auto"},
        {"channel_axis": 0, "block_axis": "auto", "block_size": 4},
    ],
)
def test_float8_encoding_rejects_auto_axis(kwargs):
    """Mirrors AffineEncoding: 'auto' cannot be resolved at export time."""
    e = _scaled("float8e4m3fn", [[0.5], [0.25]], **kwargs)
    with pytest.raises(RuntimeError, match="auto"):
        _ = e.to_qnn_encoding_dict("2.0.0")


@pytest.mark.parametrize(
    "dtype, expected_max", [("float8e4m3fn", 448.0), ("float8e5m2", 57344.0)]
)
def test_float8_encoding_to_TfEncoding(dtype: str, expected_max: float):
    """min/max must describe the float8 range, not an integer-derived grid."""
    scale = 0.5
    (tf_encoding,) = _scaled(dtype, scale).to_TfEncoding()

    assert tf_encoding.delta == approx(scale, rel=1e-6)
    assert tf_encoding.offset == 0
    assert tf_encoding.bw == 8
    assert tf_encoding.max == approx(expected_max * scale, rel=1e-6)
    assert tf_encoding.min == approx(-expected_max * scale, rel=1e-6)


def test_plain_cast_float_has_no_grid():
    """fp16/bf16 carry no scale, so there is no TfEncoding to produce."""
    assert not _float16.is_scaled
    assert not _bfloat16.is_scaled
    with pytest.raises(RuntimeError, match="plain cast"):
        _ = _float16.to_TfEncoding()


@pytest.mark.parametrize(
    "encoding, fields",
    [
        (_float16, (5, 10, False, False)),
        (_bfloat16, (8, 7, False, False)),
    ],
)
def test_plain_cast_float_preserves_frozen_dataclass_behavior(encoding, fields):
    """The class merge must not change the pre-existing fp16/bf16 value objects."""
    exponent_bits, mantissa_bits, finite, unsigned_zero = fields
    assert repr(encoding) == (
        f"FloatEncoding(exponent_bits={exponent_bits}, "
        f"mantissa_bits={mantissa_bits}, finite={finite}, "
        f"unsigned_zero={unsigned_zero})"
    )
    assert hash(encoding) == hash(fields)
    with pytest.raises(FrozenInstanceError):
        encoding.exponent_bits = exponent_bits + 1
    with pytest.raises(FrozenInstanceError):
        del encoding.exponent_bits


@pytest.mark.parametrize(
    "field, value",
    [("exponent_bits", 5), ("scale", np.array(0.25)), ("channel_axis", 0)],
)
def test_scaled_float_encoding_is_frozen(field, value):
    """Scaled encodings are value objects too; the format and grid can't be rewritten."""
    encoding = _scaled("float8e4m3fn", 0.5)
    with pytest.raises(FrozenInstanceError):
        setattr(encoding, field, value)


def test_scaled_float_encoding_hash_is_stable_when_scale_changes():
    """Hashing mutable ndarray bytes would corrupt sets after in-place scale updates."""
    encoding = _scaled("float8e4m3fn", 0.5)
    encodings = {encoding}
    original_hash = hash(encoding)

    encoding.scale[...] = 0.25

    assert hash(encoding) == original_hash
    assert encoding in encodings


def test_float8_encoding_allclose_and_auto_axis_equality():
    """Keep the comparison helpers formerly inherited from AffineEncoding."""
    expected = _scaled(
        "float8e4m3fn",
        [[0.5, 0.25]],
        channel_axis=0,
        block_axis=1,
        block_size=4,
    )
    loaded = _scaled(
        "float8e4m3fn",
        [0.500001, 0.250001],
        channel_axis="auto",
        block_axis="auto",
        block_size=4,
    )

    assert not expected.is_equal(loaded)
    assert expected.allclose(loaded, atol=2e-6, allow_auto_axis=True)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"scale": [[0.5, 0.25]], "block_axis": 1, "block_size": 4}, "channel_axis"),
        (
            {"scale": [[0.5, 0.25]], "channel_axis": 0, "block_axis": 1},
            "both specified",
        ),
        (
            {
                "scale": [0.5, 0.25],
                "channel_axis": 0,
                "block_axis": -1,
                "block_size": 4,
            },
            "block_axis",
        ),
    ],
)
def test_float8_encoding_rejects_invalid_block_granularity(kwargs, match):
    with pytest.raises(ValueError, match=match):
        _scaled("float8e4m3fn", **kwargs)


@pytest.mark.parametrize("dtype", ["float8e4m3fn", "float8e5m2"])
@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"channel_axis": 0},
        {"channel_axis": 0, "block_axis": 1, "block_size": 4},
    ],
    ids=["per_tensor", "per_channel", "blockwise"],
)
def test_float8_encoding_2_0_0_round_trip(dtype: str, kwargs: dict):
    """A 2.0.0 dict must parse back into an equal encoding, at every granularity."""
    if "block_axis" in kwargs:
        scale = np.arange(1, 7, dtype=np.float32).reshape(3, 2) / 8
    elif "channel_axis" in kwargs:
        scale = np.array([[0.5], [0.25]], dtype=np.float32)
    else:
        scale = np.array(0.5, dtype=np.float32)

    e = _scaled(dtype, scale, **kwargs)
    d = e.to_qnn_encoding_dict("2.0.0")
    # The 2.0.0 dict carries only one axis, so a blockwise dict cannot express the
    # channel axis; it is recovered from default_channel_axis, as for AffineEncoding.
    loaded = FloatEncoding.from_qnn_encoding_dict(
        d, default_channel_axis=e.channel_axis if e.block_axis is not None else None
    )

    assert loaded.dtype == e.dtype
    assert loaded.channel_axis == e.channel_axis
    assert loaded.block_axis == e.block_axis
    assert loaded.block_size == e.block_size
    assert np.allclose(
        np.asarray(loaded.scale).flatten(), np.asarray(e.scale).flatten()
    )


def test_float8_encoding_equality_distinguishes_formats():
    """(float, 8) cannot tell e4m3fn from e5m2, so equality must use the format fields."""
    assert _scaled("float8e4m3fn", 0.5) != _scaled("float8e5m2", 0.5)
    assert _scaled("float8e4m3fn", 0.5) != _scaled("float8e4m3fn", 0.25)
    assert _scaled("float8e4m3fn", 0.5) == _scaled("float8e4m3fn", 0.5)
    # A scaled encoding is never equal to the bare format constant
    assert _scaled("float8e4m3fn", 0.5) != _float8e4m3fn


def _mxfp4_scale() -> np.ndarray:
    """(out_channels=3, num_blocks=2) grid of float8e8m0 scales, including both range ends."""
    return np.array([[0.5, 2.0**-127], [1.0, 2.0**127], [4.0, 0.125]])


def test_float4e2m1_format():
    """
    e2m1 has no NaN encoding, so all of its top exponent is usable: max = 1.5 * 2**2.
    The FP8 "fn" convention (all-ones mantissa at the top exponent is NaN) would give 4.0.
    """
    assert _float4e2m1.dtype == "float4e2m1"
    assert _float4e2m1.bitwidth == 4
    assert _float4e2m1.max_representable == 6.0
    assert qtype.from_string("float4e2m1") == qtype.float(2, 1, True, False)

    # The shared helper also builds encodings from min/max, so it must agree
    assert _max_representable_value(qtype.from_string("float4e2m1")) == 6.0
    tf_encoding = create_encoding_from_min_max_for_precision(
        -6.0, 6.0, qtype.from_string("float4e2m1"), use_symmetric_encodings=True
    )
    assert tf_encoding.delta == 1.0
    assert tf_encoding.max == 6.0

    (tf_encoding,) = FloatEncoding(
        2, 1, True, False, scale=np.array(0.5)
    ).to_TfEncoding()
    assert tf_encoding.max == 3.0
    assert tf_encoding.min == -3.0
    assert tf_encoding.bw == 4


@pytest.mark.parametrize(
    "exponent_bits, mantissa_bits, expected_max",
    [(2, 1, 6.0), (2, 3, 7.5), (3, 2, 28.0)],
    ids=["fp4_e2m1", "fp6_e2m3", "fp6_e3m2"],
)
def test_mx_sub_byte_float_max_representable(
    exponent_bits, mantissa_bits, expected_max
):
    """Max values of the OCP MX sub-byte formats, none of which encode inf/NaN."""
    precision = qtype.float(exponent_bits, mantissa_bits, finite=True)
    assert _max_representable_value(precision) == expected_max


@pytest.mark.parametrize("scale_dtype", [np.float32, np.float64])
def test_mxfp4_encoding(scale_dtype):
    scale = _mxfp4_scale().astype(scale_dtype)
    e = _MXFP4Encoding(scale, channel_axis=0, block_axis=1, block_size=32)

    assert e.dtype == "float4e2m1"
    assert e.bitwidth == 4
    assert e.max_representable == 6.0
    assert e.is_scaled
    assert e._encoding_type().name == "PER_BLOCK"


def test_mxfp4_encoding_2_0_0_round_trip():
    """
    The 2.0.0 schema has no MXFP4 dtype; MXFP4 is a blockwise float4e2m1 encoding, as
    aimet-torch exports it. Generic dispatch parses float4e2m1 as MXFP4.
    """
    e = _MXFP4Encoding(_mxfp4_scale(), channel_axis=0, block_axis=1, block_size=32)
    d = e.to_qnn_encoding_dict("2.0.0")
    assert d == {
        "output_dtype": "float4e2m1",
        "y_scale": _mxfp4_scale().tolist(),
        "axis": 1,
        "block_size": 32,
    }

    loaded = EncodingBase.from_qnn_encoding_dict(d, default_channel_axis=0)
    assert type(loaded) is _MXFP4Encoding
    assert loaded == e
    assert _MXFP4Encoding.from_qnn_encoding_dict(d, default_channel_axis=0) == e

    # Parsing as FloatEncoding explicitly skips the MXFP4 checks; it converts back.
    generic = FloatEncoding.from_qnn_encoding_dict(d, default_channel_axis=0)
    assert type(generic) is FloatEncoding
    assert generic != e  # equality is type-strict, like the float8 constants
    assert generic.allclose(e, rtol=0, atol=0)
    assert _MXFP4Encoding.from_float_encoding(generic) == e


@pytest.mark.parametrize(
    "encoding_dict, match",
    [
        (
            {
                "output_dtype": "float4e2m1",
                "y_scale": [[0.75]],
                "axis": 1,
                "block_size": 32,
            },
            "float8e8m0",
        ),
        ({"output_dtype": "float4e2m1", "y_scale": [0.5, 1.0], "axis": 0}, "blockwise"),
    ],
    ids=["non_e8m0_scale", "per_channel"],
)
def test_float4e2m1_encoding_dict_rejected_unless_mxfp4(encoding_dict, match):
    """FP4 is only supported as MXFP4, so generic dispatch must not let other FP4 grids in."""
    with pytest.raises(ValueError, match=match):
        EncodingBase.from_qnn_encoding_dict(encoding_dict, default_channel_axis=0)


def test_mxfp4_encoding_from_float_encoding():
    e = _MXFP4Encoding(_mxfp4_scale(), channel_axis=0, block_axis=1, block_size=32)
    assert _MXFP4Encoding.from_float_encoding(e) is e

    fp8 = FloatEncoding(
        4,
        3,
        True,
        False,
        scale=_mxfp4_scale(),
        channel_axis=0,
        block_axis=1,
        block_size=32,
    )
    with pytest.raises(ValueError, match="float4e2m1"):
        _MXFP4Encoding.from_float_encoding(fp8)

    affine = AffineEncoding(scale=np.array(0.5), offset=np.array(0.0), dtype="int8")
    with pytest.raises(TypeError):
        _MXFP4Encoding.from_float_encoding(affine)


@pytest.mark.parametrize(
    "bad_scale",
    [0.75, 3.0, 2.0**-128, 2.0**128, 0.0, -0.5, np.inf, np.nan],
    ids=["0.75", "3", "2^-128", "2^128", "zero", "negative", "inf", "nan"],
)
def test_mxfp4_encoding_rejects_non_e8m0_scale(bad_scale):
    scale = _mxfp4_scale()
    scale[1, 0] = bad_scale
    with pytest.raises(ValueError, match="float8e8m0"):
        _MXFP4Encoding(scale, channel_axis=0, block_axis=1, block_size=32)


@pytest.mark.parametrize(
    "scale, channel_axis",
    [(np.array(0.5), None), (np.array([0.5, 1.0]), 0)],
    ids=["per_tensor", "per_channel"],
)
def test_mxfp4_encoding_requires_blockwise(scale, channel_axis):
    with pytest.raises(ValueError, match="blockwise"):
        _MXFP4Encoding(
            scale, channel_axis=channel_axis, block_axis=None, block_size=None
        )


@pytest.mark.parametrize("frozen", [False, True])
def test_float4e2m1_encoding_cannot_load_to_quantizer(frozen):
    """
    FP4 has no QcQuantizeOp kernel. Loading must fail without touching the quantizer, even
    when it is frozen (where set_precision is a no-op and would not raise on its own).
    """
    qtzr = QcQuantizeOp(
        libquant_info.QcQuantizeInfo(),
        quant_scheme=QuantScheme.post_training_tf,
        op_mode=OpMode.quantizeDequantize,
        bitwidth=8,
        use_symmetric_encodings=True,
        tensor_quantizer_params=TensorQuantizerParams(
            tensor_shape=(3, 64), channel_axis=0, block_axis=1
        ),
    )
    if frozen:
        qtzr.freeze_encodings()

    e = _MXFP4Encoding(_mxfp4_scale(), channel_axis=0, block_axis=1, block_size=32)
    for encoding in (
        e,
        FloatEncoding.from_qnn_encoding_dict(e.to_qnn_encoding_dict("2.0.0")),
    ):
        with pytest.raises(NotImplementedError, match="float4e2m1"):
            encoding.load_to(qtzr)

    assert qtzr.precision() == qtype.int(8)
    assert not qtzr.is_initialized()

    with pytest.raises(NotImplementedError):
        _MXFP4Encoding.from_quantizer(qtzr)


def test_scaled_float16_encoding_still_loads_to_quantizer():
    """The FP4 guard in load_to must not reject 16-bit floats, which set_precision allows."""
    qtzr = QcQuantizeOp(
        libquant_info.QcQuantizeInfo(),
        quant_scheme=QuantScheme.post_training_tf,
        op_mode=OpMode.quantizeDequantize,
        bitwidth=8,
        use_symmetric_encodings=True,
        tensor_quantizer_params=TensorQuantizerParams(
            tensor_shape=(4, 4), channel_axis=0, block_axis=1
        ),
    )
    encoding = EncodingBase.from_qnn_encoding_dict(
        {"output_dtype": "float16", "y_scale": 1.0}
    )

    encoding.load_to(qtzr)

    assert qtzr.precision() == qtype.from_string("float16")
    assert qtzr.is_initialized()


def _nvfp4_scale_q() -> np.ndarray:
    """
    (out_channels=3, num_blocks=2) grid of float8e4m3fn block scales, including the max
    (448), the smallest subnormal (2**-9), and a value with all mantissa bits set (1.875).
    """
    return np.array([[448.0, 2.0**-9], [1.0, 1.875], [0.3125, 96.0]])


def _nvfp4_encoding(meta_scale: float = 0.01) -> _NVFP4Encoding:
    meta_scale = np.float32(meta_scale)
    scale = _nvfp4_scale_q().astype(np.float32) * meta_scale
    return _NVFP4Encoding(
        scale, meta_scale, channel_axis=0, block_axis=1, block_size=16
    )


def test_nvfp4_encoding():
    e = _nvfp4_encoding()

    assert e.dtype == "float4e2m1"
    assert e.bitwidth == 4
    assert e.max_representable == 6.0
    assert e.is_scaled
    assert e._encoding_type().name == "PER_BLOCK"
    assert e.meta_scale == np.float32(0.01)
    assert e.meta_scale.dtype == np.float32
    np.testing.assert_array_equal(e.scale_q, _nvfp4_scale_q())
    assert "meta_scale=0.01" in repr(e)


def test_nvfp4_encoding_2_1_0_round_trip():
    """
    2.1.0 nests NVFP4's float8e4m3fn block scales and float32 meta_scale in y_scale, as
    aimet-torch exports it. Generic dispatch parses that as NVFP4.
    """
    e = _nvfp4_encoding()
    d = e.to_qnn_encoding_dict("2.1.0")
    assert d == {
        "output_dtype": "float4e2m1",
        "y_scale": {
            "x": _nvfp4_scale_q().tolist(),
            "x_scale": float(np.float32(0.01)),
            "input_dtype": "float8e4m3fn",
        },
        "axis": 1,
        "block_size": 16,
    }

    loaded = EncodingBase.from_qnn_encoding_dict(d, default_channel_axis=0)
    assert type(loaded) is _NVFP4Encoding
    assert loaded == e
    assert _NVFP4Encoding.from_qnn_encoding_dict(d, default_channel_axis=0) == e

    # aimet-torch may also write x_scale as a one-element list
    d["y_scale"]["x_scale"] = [d["y_scale"]["x_scale"]]
    assert EncodingBase.from_qnn_encoding_dict(d, default_channel_axis=0) == e


@pytest.mark.parametrize("encoding_version", ["0.6.1", "1.0.0", "2.0.0"])
def test_nvfp4_encoding_requires_2_1_0(encoding_version):
    with pytest.raises(RuntimeError, match="2.1.0"):
        _nvfp4_encoding().to_qnn_encoding_dict(encoding_version)


def test_nvfp4_encoding_equality_includes_meta_scale():
    """The same block scales split differently between scale_q and meta_scale differ."""
    scale = np.array([[2.0, 4.0], [1.0, 8.0], [0.5, 16.0]])
    e = _NVFP4Encoding(scale, 0.5, channel_axis=0, block_axis=1, block_size=16)
    other = _NVFP4Encoding(scale, 0.25, channel_axis=0, block_axis=1, block_size=16)
    np.testing.assert_array_equal(other.scale_q, 2 * e.scale_q)
    assert other != e
    assert not other.allclose(e)
    assert _NVFP4Encoding(scale, 0.5, channel_axis=0, block_axis=1, block_size=16) == e

    mxfp4 = _MXFP4Encoding(np.ones((3, 2)), channel_axis=0, block_axis=1, block_size=16)
    assert mxfp4 != _NVFP4Encoding(
        np.ones((3, 2)), np.float32(1), channel_axis=0, block_axis=1, block_size=16
    )


@pytest.mark.parametrize(
    "bad_scale_q",
    [1.0625, 480.0, 2.0**-10, 0.0, -1.0, np.inf, np.nan],
    ids=[
        "4_mantissa_bits",
        "above_448",
        "below_subnormal",
        "zero",
        "negative",
        "inf",
        "nan",
    ],
)
def test_nvfp4_encoding_rejects_non_e4m3_scale(bad_scale_q):
    scale_q = _nvfp4_scale_q()
    scale_q[1, 0] = bad_scale_q
    with pytest.raises(ValueError, match="float8e4m3fn"):
        _NVFP4Encoding(scale_q * 0.5, 0.5, channel_axis=0, block_axis=1, block_size=16)


@pytest.mark.parametrize(
    "meta_scale",
    [0.0, -1.0, np.inf, np.nan, [0.5, 0.5]],
    ids=["zero", "negative", "inf", "nan", "vector"],
)
def test_nvfp4_encoding_rejects_bad_meta_scale(meta_scale):
    with pytest.raises(ValueError, match="meta_scale"):
        _NVFP4Encoding(
            _nvfp4_scale_q(), meta_scale, channel_axis=0, block_axis=1, block_size=16
        )


def test_nvfp4_encoding_requires_blockwise():
    with pytest.raises(ValueError, match="blockwise"):
        _NVFP4Encoding(
            np.array([0.5, 1.0]), 1.0, channel_axis=0, block_axis=None, block_size=None
        )


@pytest.mark.parametrize(
    "y_scale, match",
    [
        ({"x": [[1.0]], "x_scale": 0.5}, "input_dtype"),
        ({"x": [[1.0]], "x_scale": 0.5, "input_dtype": "float8e5m2"}, "input_dtype"),
        (
            {"x": [[1.0]], "x_scale": [0.5, 0.5], "input_dtype": "float8e4m3fn"},
            "scalar",
        ),
        (
            {"x": [[1.0]], "x_scale": 0.5, "input_dtype": "float8e4m3fn", "axis": 0},
            "single meta_scale",
        ),
    ],
    ids=["no_input_dtype", "e5m2", "vector_meta_scale", "per_channel_meta_scale"],
)
def test_nvfp4_encoding_dict_rejected(y_scale, match):
    encoding_dict = {
        "output_dtype": "float4e2m1",
        "y_scale": y_scale,
        "axis": 1,
        "block_size": 16,
    }
    with pytest.raises(ValueError, match=match):
        EncodingBase.from_qnn_encoding_dict(encoding_dict, default_channel_axis=0)


def test_nvfp4_encoding_cannot_load_to_quantizer():
    qtzr = QcQuantizeOp(
        libquant_info.QcQuantizeInfo(),
        quant_scheme=QuantScheme.post_training_tf,
        op_mode=OpMode.quantizeDequantize,
        bitwidth=8,
        use_symmetric_encodings=True,
        tensor_quantizer_params=TensorQuantizerParams(
            tensor_shape=(3, 32), channel_axis=0, block_axis=1
        ),
    )
    with pytest.raises(NotImplementedError, match="float4e2m1"):
        _nvfp4_encoding().load_to(qtzr)
    assert not qtzr.is_initialized()

    with pytest.raises(NotImplementedError):
        _NVFP4Encoding.from_quantizer(qtzr)


@pytest.mark.parametrize(
    "shape, channel_axis, block_axis",
    [((10, 4), 0, 1), ((4, 10), 1, 0), ((10, 4, 1, 1), 0, 1)],
    ids=["gemm", "matmul", "conv"],
)
def test_lpbq_encoding_2_1_0_round_trip(shape, channel_axis, block_axis):
    """
    2.1.0 nests LPBQ's integer block scales in y_scale, dequantized by the flat
    per-channel float scales along the channel axis, as aimet-torch exports LPBQ.
    """
    rng = np.random.default_rng(0)
    per_block_int_scale = rng.integers(1, 16, shape)
    per_channel_shape = list(shape)
    per_channel_shape[block_axis] = 1
    per_channel_float_scale = rng.uniform(0.01, 0.1, per_channel_shape)
    e = LPBQEncoding(
        per_channel_float_scale=per_channel_float_scale,
        per_block_int_scale=per_block_int_scale,
        dtype="int4",
        channel_axis=channel_axis,
        block_axis=block_axis,
        block_size=32,
    )

    d = e.to_qnn_encoding_dict("2.1.0")
    assert d == {
        "output_dtype": "int4",
        "y_scale": {
            "x": per_block_int_scale.tolist(),
            "x_scale": per_channel_float_scale.flatten().tolist(),
            "axis": channel_axis,
        },
        "axis": block_axis,
        "block_size": 32,
    }

    loaded = EncodingBase.from_qnn_encoding_dict(d)
    assert type(loaded) is LPBQEncoding
    assert loaded.to_qnn_encoding_dict("2.0.0") == e.to_qnn_encoding_dict("2.0.0")
    assert loaded.channel_axis == channel_axis


def test_lpbq_encoding_2_1_0_requires_channel_axis():
    e = LPBQEncoding(
        per_channel_float_scale=np.full((3, 1, 1), 0.1),
        per_block_int_scale=np.ones((3, 2, 1), dtype=np.int64),
        dtype="int4",
        channel_axis="auto",
        block_axis=1,
        block_size=32,
    )
    with pytest.raises(RuntimeError, match="2.1.0"):
        e.to_qnn_encoding_dict("2.1.0")


@pytest.mark.parametrize(
    "encoding",
    [
        AffineEncoding(
            scale=np.array([0.5, 0.25]),
            offset=np.zeros(2),
            dtype="int8",
            channel_axis=0,
        ),
        FloatEncoding(4, 3, True, False, scale=np.array(0.5)),
        _MXFP4Encoding(np.ones((2, 2)), channel_axis=0, block_axis=1, block_size=32),
        _float16,
    ],
    ids=["affine", "fp8", "mxfp4", "float16"],
)
def test_2_1_0_encoding_is_2_0_0_without_quantized_scale(encoding):
    assert encoding.to_qnn_encoding_dict("2.1.0") == encoding.to_qnn_encoding_dict(
        "2.0.0"
    )
