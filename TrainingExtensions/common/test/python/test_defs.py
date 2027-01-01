# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause


import pytest

try:
    from aimet_onnx.common.defs import qtype, QTYPE_ALIASES, QuantizationDataType
except ImportError:
    from aimet_torch.common.defs import qtype, QTYPE_ALIASES, QuantizationDataType


def test_qtypes():
    assert str(qtype.float(5, 10, False, False)) == "float16"
    assert str(qtype.float(2, 1, False, False)) == "float4e2m1"
    assert str(qtype.float(4, 3, True, False)) == "float8e4m3fn"
    assert str(qtype.float(4, 3, True, True)) == "float8e4m3fnuz"
    assert str(qtype.float(5, 2, False, False)) == "float8e5m2"

    assert str(qtype.int(3)) == "int3"
    assert qtype.int(16) == QTYPE_ALIASES["int16"]
    assert qtype.int(8).bits == 8

    assert qtype.float(5, 10, False, False) == QTYPE_ALIASES["float16"]
    assert QTYPE_ALIASES["float16"].mantissa_bits == 10
    assert QTYPE_ALIASES["float16"].exponent_bits == 5
    assert qtype.from_string("float8e4m3fn") == QTYPE_ALIASES["float8e4m3fn"]
    assert qtype.from_string("float8e5m2") == QTYPE_ALIASES["float8e5m2"]
    # ONNX FLOAT4E2M1 (OCP FP4) is finite: it has no inf/NaN encodings
    assert qtype.from_string("float4e2m1") == qtype.float(2, 1, True, False)
    assert str(qtype.float(2, 1, True, False)) == "float4e2m1"


def test_invalid_qtypes():
    with pytest.raises(ValueError):
        qtype.int(0)

    with pytest.raises(ValueError):
        qtype.float(-1, 4)

    with pytest.raises(ValueError):
        qtype.float(1, -1)


def test_as_qtype():
    for key, value in QTYPE_ALIASES.items():
        assert qtype.as_qtype(key) == value
        assert qtype.as_qtype(value) == value

    with pytest.raises(TypeError):
        qtype.as_qtype(4)

    with pytest.raises(ValueError):
        qtype.as_qtype("invalid alias")


def test_from_legacy_repr_reports_unsupported_bitwidth():
    with pytest.raises(ValueError, match="got 12$"):
        qtype.from_legacy_repr(QuantizationDataType.float, 12)
