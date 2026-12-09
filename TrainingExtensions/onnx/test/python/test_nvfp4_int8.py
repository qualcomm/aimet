# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

import json
from unittest import mock

import numpy as np
import onnx
import pytest
from onnx import numpy_helper
from packaging import version

from aimet_onnx import qtype, quantsim
from aimet_onnx._encoding import _MXFP4Encoding, _NVFP4Encoding
from aimet_onnx._nvfp4 import snap_to_nvfp4
from aimet_onnx.quantsim import (
    QuantizationSimModel,
    encodings_to_onnx_qdq,
    load_encodings_to_sim,
    set_lpbq_for_params,
    set_mxfp4_int8_for_params,
    set_nvfp4_int8_for_params,
)
from aimet_onnx.utils import make_dummy_input

from .models import models_for_tests
from .test_mxfp4_int8 import (
    CPU_PROVIDERS,
    _LAYOUTS,
    _constant,
    _consumer,
    _gemm_with_bias_model,
    _initializer,
    _make_mxfp4,
    _mxfp4_int8_sim,
    _quantizer_state,
    _sim_with_int4_params,
    _two_matmul_model,
)


def _make_nvfp4(model, name, channel_axis, block_axis, seed=0):
    """Replace initializer ``name`` with an NVFP4 weight; return its NVFP4 encoding."""
    init = _initializer(model, name)
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(tuple(init.dims)).astype(np.float32)
    encoding, w_nvfp4, _ = snap_to_nvfp4(w, channel_axis, block_axis)
    init.CopyFrom(numpy_helper.from_array(w_nvfp4, name))
    return encoding


@pytest.mark.parametrize("layout", _LAYOUTS)
def test_set_nvfp4_int8_for_params(layout):
    """
    Given: a model whose weight is already NVFP4
    When: set_nvfp4_int8_for_params is called
    Then: the weight's NVFP4 encoding is recovered and recorded, the weight is left
          unchanged, and its quantizer becomes per-channel symmetric INT8
    """
    build, op_type, channel_axis, block_axis = _LAYOUTS[layout]
    model = build()
    expected_encoding = _make_nvfp4(model, "weight", channel_axis, block_axis)
    weight_before = numpy_helper.to_array(_initializer(model, "weight")).copy()

    sim = _sim_with_int4_params(model)
    set_nvfp4_int8_for_params(sim, op_types={op_type})

    assert sim._fp4_param_encodings == {"weight": expected_encoding}
    assert isinstance(sim._fp4_param_encodings["weight"], _NVFP4Encoding)
    assert expected_encoding.block_size == 16

    weight_after = numpy_helper.to_array(_initializer(sim.model.model, "weight"))
    np.testing.assert_array_equal(weight_after, weight_before)

    qtzr = sim.qc_quantize_op_dict["weight"]
    assert _quantizer_state(qtzr) == (qtype.int(8), True, channel_axis, 0, True)

    sim.compute_encodings([make_dummy_input(sim.model.model)])
    assert len(qtzr.get_encodings()) == weight_before.shape[channel_axis]


def test_set_nvfp4_int8_for_params_nodes_to_include():
    model = _two_matmul_model()
    expected = _make_nvfp4(model, "w1", 1, 0)
    _make_nvfp4(model, "w2", 1, 0, seed=1)
    sim = _sim_with_int4_params(model)
    w2_state = _quantizer_state(sim.qc_quantize_op_dict["w2"])

    set_nvfp4_int8_for_params(sim, nodes_to_include={"matmul1"})

    assert sim._fp4_param_encodings == {"w1": expected}
    assert _quantizer_state(sim.qc_quantize_op_dict["w1"])[:2] == (qtype.int(8), True)
    assert _quantizer_state(sim.qc_quantize_op_dict["w2"]) == w2_state


def test_set_nvfp4_int8_for_params_skips_weights_not_nvfp4():
    """
    Given: two weights, of which only w1 is NVFP4
    When: both are selected by op type, without strict
    Then: w1 is set to NVFP4-INT8, and w2 is skipped with a warning naming it
    """
    model = _two_matmul_model()
    expected = _make_nvfp4(model, "w1", 1, 0)  # w2 keeps its random float values
    sim = _sim_with_int4_params(model)
    w2_state = _quantizer_state(sim.qc_quantize_op_dict["w2"])

    with mock.patch.object(quantsim.logger, "warning") as warning:
        set_nvfp4_int8_for_params(sim, op_types="MatMul")

    assert sim._fp4_param_encodings == {"w1": expected}
    assert _quantizer_state(sim.qc_quantize_op_dict["w2"]) == w2_state
    (message, *args), _ = warning.call_args
    assert "NVFP4" in message % tuple(args) and "w2" in message % tuple(args)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"op_types": "MatMul", "strict": True},
        {"nodes_to_include": {"matmul1", "matmul2"}},
    ],
    ids=["strict", "nodes_to_include"],
)
def test_set_nvfp4_int8_for_params_raises_if_weight_not_nvfp4(kwargs):
    """
    Given: two weights, of which only w1 is NVFP4
    When: both are set to NVFP4-INT8 with strict=True, or by name
    Then: it raises, naming w2, and neither quantizer is changed
    """
    model = _two_matmul_model()
    _make_nvfp4(model, "w1", 1, 0)
    sim = QuantizationSimModel(model, providers=CPU_PROVIDERS)
    states = {
        name: _quantizer_state(sim.qc_quantize_op_dict[name]) for name in ("w1", "w2")
    }

    with pytest.raises(ValueError, match="w2") as e:
        set_nvfp4_int8_for_params(sim, **kwargs)

    assert "w1" not in str(e.value)
    assert "NVFP4" in str(e.value)
    assert sim._fp4_param_encodings == {}
    for name, state in states.items():
        assert _quantizer_state(sim.qc_quantize_op_dict[name]) == state


def test_set_nvfp4_int8_for_params_accepts_mxfp4_weight():
    """
    An MXFP4 weight is also NVFP4: a power-of-two block scale is a float8e4m3fn value times
    the meta scale, as long as the weight's block scales span less than float8e4m3fn's
    range (about 17 octaves).
    """
    model = models_for_tests.weight_matmul_model(64, 24)
    _make_mxfp4(model, "weight", 1, 0)
    weight = numpy_helper.to_array(_initializer(model, "weight")).copy()
    sim = QuantizationSimModel(model, providers=CPU_PROVIDERS)

    set_nvfp4_int8_for_params(sim, op_types="MatMul")

    encoding = sim._fp4_param_encodings["weight"]
    assert isinstance(encoding, _NVFP4Encoding)
    _, snapped, num_changed = snap_to_nvfp4(weight, 1, 0)
    assert num_changed == 0
    np.testing.assert_array_equal(snapped, weight)


def test_set_nvfp4_int8_for_params_incompatible_shape():
    """
    Input channels not divisible by 16 are skipped when selecting by op type, and raise
    when the node is named explicitly or strict=True.
    """
    model = models_for_tests.weight_matmul_model(40, 24)
    sim = QuantizationSimModel(model, providers=CPU_PROVIDERS)
    state = _quantizer_state(sim.qc_quantize_op_dict["weight"])

    set_nvfp4_int8_for_params(sim, op_types="MatMul")
    assert sim._fp4_param_encodings == {}
    assert _quantizer_state(sim.qc_quantize_op_dict["weight"]) == state

    with pytest.raises(ValueError, match="NVFP4-INT8.*blocks of 16"):
        set_nvfp4_int8_for_params(sim, op_types="MatMul", strict=True)
    with pytest.raises(ValueError, match="blocks of 16"):
        set_nvfp4_int8_for_params(sim, nodes_to_include={"matmul"})


def test_set_nvfp4_int8_for_params_unsupported_op_type():
    model = models_for_tests.conv_model(
        (64, 16, 3, 3), [1, 64, 6, 6], [1, 16, 8, 8], transpose=True
    )
    sim = QuantizationSimModel(model, providers=CPU_PROVIDERS)

    set_nvfp4_int8_for_params(sim, op_types="ConvTranspose")
    assert sim._fp4_param_encodings == {}

    with pytest.raises(ValueError, match="ConvTranspose is not supported"):
        set_nvfp4_int8_for_params(sim, nodes_to_include={"conv"})


def test_set_nvfp4_int8_for_params_bias_is_per_channel():
    model = _gemm_with_bias_model()
    _make_nvfp4(model, "weight", 0, 1)
    sim = _sim_with_int4_params(model)
    assert not sim.qc_quantize_op_dict["bias"].quant_info.usePerChannelMode

    set_nvfp4_int8_for_params(sim, op_types="Gemm")

    bias_qtzr = sim.qc_quantize_op_dict["bias"]
    assert bias_qtzr.quant_info.usePerChannelMode
    assert bias_qtzr.use_symmetric_encodings


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({}, ValueError),
        ({"op_types": "MatMul", "nodes_to_include": {"matmul"}}, ValueError),
        ({"nodes_to_include": {"matmul"}, "nodes_to_exclude": {"matmul"}}, ValueError),
        ({"nodes_to_include": {"matmul"}, "strict": False}, TypeError),
    ],
)
def test_node_selection_arguments(kwargs, error):
    """NVFP4-INT8, MXFP4-INT8, and LPBQ share the same node selection rules."""
    sim = QuantizationSimModel(
        models_for_tests.weight_matmul_model(64, 24), providers=CPU_PROVIDERS
    )
    with pytest.raises(error):
        set_nvfp4_int8_for_params(sim, **kwargs)
    with pytest.raises(error):
        set_lpbq_for_params(sim, 4, 32, **kwargs)


def test_mxfp4_and_nvfp4_in_one_sim():
    """Different layers can be MXFP4-INT8 and NVFP4-INT8, and the last call wins."""
    model = _two_matmul_model()
    _make_mxfp4(model, "w1", 1, 0)
    nvfp4_encoding = _make_nvfp4(model, "w2", 1, 0)
    sim = QuantizationSimModel(model, providers=CPU_PROVIDERS)

    set_mxfp4_int8_for_params(sim, nodes_to_include={"matmul1"})
    set_nvfp4_int8_for_params(sim, nodes_to_include={"matmul2"})

    assert isinstance(sim._fp4_param_encodings["w1"], _MXFP4Encoding)
    assert sim._fp4_param_encodings["w2"] == nvfp4_encoding
    sim.compute_encodings([make_dummy_input(sim.model.model)])


def test_int8_stage_is_exact_on_single_block_channels():
    """
    A channel with a single NVFP4 block fits an exact INT8 grid, so the INT8 stage uses it
    instead of min/max and doesn't move the NVFP4 values.
    """
    model = models_for_tests.weight_gemm_model(16, 8, transposed_weight=True)
    _make_nvfp4(model, "weight", 0, 1)
    weight = numpy_helper.to_array(_initializer(model, "weight")).copy()
    sim = QuantizationSimModel(model, providers=CPU_PROVIDERS)
    set_nvfp4_int8_for_params(sim, op_types="Gemm")

    sim.compute_encodings([make_dummy_input(sim.model.model)])

    qtzr = sim.qc_quantize_op_dict["weight"]
    np.testing.assert_allclose(
        qtzr.quantize_dequantize(weight.copy()), weight, rtol=1e-6
    )


def test_int8_stage_is_min_max_on_wide_channels():
    """Wide NVFP4 channels don't fit an exact INT8 grid, so they keep min/max scales."""
    model = models_for_tests.weight_gemm_model(256, 8, transposed_weight=True)
    _make_nvfp4(model, "weight", 0, 1)

    reference = QuantizationSimModel(model, providers=CPU_PROVIDERS)
    reference.compute_encodings([make_dummy_input(model)])
    min_max_deltas = [
        e.delta for e in reference.qc_quantize_op_dict["weight"].get_encodings()
    ]

    sim = QuantizationSimModel(model, providers=CPU_PROVIDERS)
    set_nvfp4_int8_for_params(sim, op_types="Gemm")
    sim.compute_encodings([make_dummy_input(model)])

    deltas = [e.delta for e in sim.qc_quantize_op_dict["weight"].get_encodings()]
    assert deltas == min_max_deltas


def _nvfp4_int8_sim(layout):
    build, op_type, channel_axis, block_axis = _LAYOUTS[layout]
    model = build()
    encoding = _make_nvfp4(model, "weight", channel_axis, block_axis)
    weight = numpy_helper.to_array(_initializer(model, "weight")).copy()
    sim = QuantizationSimModel(model, providers=CPU_PROVIDERS)
    set_nvfp4_int8_for_params(sim, op_types=op_type)
    sim.compute_encodings([make_dummy_input(sim.model.model)])
    return sim, encoding, weight


def _attrs(node: onnx.NodeProto) -> dict:
    return {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}


def _producer(model: onnx.ModelProto, tensor_name: str) -> onnx.NodeProto:
    (node,) = [node for node in model.graph.node if tensor_name in node.output]
    return node


@pytest.mark.parametrize("layout", _LAYOUTS)
def test_to_onnx_qdq_nvfp4_int8(layout):
    """
    When: an NVFP4-INT8 sim is exported to ONNX QDQ
    Then: the weight stays on the NVFP4 grid and feeds an FP4 Q/DQ whose block scale is a
          DequantizeLinear of the float8e4m3fn block scales by the float32 meta scale,
          followed by the per-channel INT8 Q/DQ
    """
    sim, nvfp4_encoding, weight = _nvfp4_int8_sim(layout)
    qtzr = sim.qc_quantize_op_dict["weight"]

    model = sim.to_onnx_qdq()
    onnx.checker.check_model(model)

    assert next(o.version for o in model.opset_import if o.domain == "") >= 23
    assert not any(node.op_type == "Identity" for node in model.graph.node)
    np.testing.assert_array_equal(_constant(model, "weight"), weight)

    fp4_q = _consumer(model, "weight")
    fp4_dq = _consumer(model, fp4_q.output[0])
    assert fp4_dq.output[0] == "weight_nvfp4_dq"
    int8_q = _consumer(model, fp4_dq.output[0])
    int8_dq = _consumer(model, int8_q.output[0])
    assert [n.op_type for n in (fp4_q, fp4_dq, int8_q, int8_dq)] == [
        "QuantizeLinear",
        "DequantizeLinear",
        "QuantizeLinear",
        "DequantizeLinear",
    ]
    assert _attrs(fp4_q) == {"axis": nvfp4_encoding.block_axis, "block_size": 16}
    assert _initializer(model, fp4_q.input[2]).data_type == onnx.TensorProto.FLOAT4E2M1

    # Block scale = DequantizeLinear(float8e4m3fn scale_q, float32 meta_scale)
    scale_dq = _producer(model, fp4_q.input[1])
    assert scale_dq.op_type == "DequantizeLinear"
    assert fp4_dq.input[1] == fp4_q.input[1]
    scale_q = _initializer(model, scale_dq.input[0])
    assert scale_q.data_type == onnx.TensorProto.FLOAT8E4M3FN
    np.testing.assert_array_equal(
        numpy_helper.to_array(scale_q).astype(np.float32), nvfp4_encoding.scale_q
    )
    meta_scale = _constant(model, scale_dq.input[1])
    assert meta_scale == nvfp4_encoding.meta_scale
    np.testing.assert_array_equal(
        numpy_helper.to_array(scale_q).astype(np.float32) * meta_scale,
        nvfp4_encoding.scale,
    )

    assert _attrs(int8_q) == {"axis": nvfp4_encoding.channel_axis}
    assert _initializer(model, int8_q.input[2]).data_type == onnx.TensorProto.INT8
    np.testing.assert_allclose(
        _constant(model, int8_q.input[1]),
        [e.delta for e in qtzr.get_encodings()],
        rtol=1e-6,
    )


@pytest.mark.skipif(
    version.parse(onnx.__version__) < version.parse("1.19.0"),
    reason="Storing FP4 constants requires onnx >= 1.19",
)
def test_to_onnx_qdq_nvfp4_int8_prequantized():
    """
    When: exported with prequantize_constants
    Then: the weight is stored as FP4 and dequantized by the FP8 block scales, and the INT8
          QDQ stays a runtime QuantizeLinear on that
    """
    sim, nvfp4_encoding, weight = _nvfp4_int8_sim("gemm_transB")

    model = sim.to_onnx_qdq(prequantize_constants=True)
    onnx.checker.check_model(model)

    weight_q = _initializer(model, "weight_q")
    assert weight_q.data_type == onnx.TensorProto.FLOAT4E2M1
    fp4_dq = _consumer(model, "weight_q")
    assert _producer(model, fp4_dq.input[1]).op_type == "DequantizeLinear"
    int8_q = _consumer(model, fp4_dq.output[0])
    assert int8_q.op_type == "QuantizeLinear"

    # The stored FP4 values dequantize back to the NVFP4 weight
    codes = numpy_helper.to_array(weight_q).astype(np.float32)
    scale = np.repeat(nvfp4_encoding.scale, 16, axis=1)
    np.testing.assert_allclose(codes * scale, weight, rtol=1e-6)


@pytest.mark.parametrize("encoding_version", ["2.1.0"])
def test_export_nvfp4_int8_encodings(tmp_path, encoding_version):
    """
    When: an NVFP4-INT8 sim is exported
    Then: as for MXFP4, the model routes the weight through an Identity alias. The weight
          carries its NVFP4 encoding, with nested float8e4m3fn block scales, and the alias
          its signed INT8 encoding.
    """
    sim, nvfp4_encoding, weight = _nvfp4_int8_sim("gemm_transB")
    qtzr = sim.qc_quantize_op_dict["weight"]

    sim.export(str(tmp_path), "model", encoding_version=encoding_version)

    model = onnx.load(tmp_path / "model.onnx")
    onnx.checker.check_model(model)
    identity = _consumer(model, "weight")
    assert identity.op_type == "Identity"
    assert identity.output[0] == "weight_nvfp4"
    assert _consumer(model, "weight_nvfp4").op_type == "Gemm"
    np.testing.assert_array_equal(_constant(model, "weight"), weight)

    with open(tmp_path / "model.encodings") as f:
        encodings = {e["name"]: e for e in json.load(f)["encodings"]}

    assert encodings["weight"] == {
        "name": "weight",
        **nvfp4_encoding.to_qnn_encoding_dict("2.1.0"),
    }
    assert encodings["weight"]["y_scale"]["input_dtype"] == "float8e4m3fn"
    int8 = encodings["weight_nvfp4"]
    assert int8["output_dtype"] == "int8"
    assert int8["axis"] == 0
    np.testing.assert_allclose(
        int8["y_scale"], [e.delta for e in qtzr.get_encodings()], rtol=1e-6
    )


@pytest.mark.parametrize("encoding_version", ["0.6.1", "1.0.0", "2.0.0"])
def test_export_nvfp4_int8_requires_2_1_0(tmp_path, encoding_version):
    sim, _, _ = _nvfp4_int8_sim("matmul")
    with pytest.raises(RuntimeError, match="2.1.0"):
        sim.export(str(tmp_path), "model", encoding_version=encoding_version)
    assert not (tmp_path / "model.encodings").exists()


def test_export_mxfp4_and_nvfp4_int8(tmp_path):
    """MXFP4-INT8 and NVFP4-INT8 weights in one sim each export with their own FP4 stage."""
    model = _two_matmul_model()
    mxfp4_encoding = _make_mxfp4(model, "w1", 1, 0)
    nvfp4_encoding = _make_nvfp4(model, "w2", 1, 0)
    sim = QuantizationSimModel(model, providers=CPU_PROVIDERS)
    set_mxfp4_int8_for_params(sim, nodes_to_include={"matmul1"})
    set_nvfp4_int8_for_params(sim, nodes_to_include={"matmul2"})
    sim.compute_encodings([make_dummy_input(sim.model.model)])

    sim.export(str(tmp_path), "model", encoding_version="2.1.0")
    with open(tmp_path / "model.encodings") as f:
        encodings = {e["name"]: e for e in json.load(f)["encodings"]}
    assert encodings["w1"] == {
        "name": "w1",
        **mxfp4_encoding.to_qnn_encoding_dict("2.1.0"),
    }
    assert encodings["w2"] == {
        "name": "w2",
        **nvfp4_encoding.to_qnn_encoding_dict("2.1.0"),
    }
    assert encodings["w1_mxfp4"]["output_dtype"] == "int8"
    assert encodings["w2_nvfp4"]["output_dtype"] == "int8"

    qdq = sim.to_onnx_qdq()
    onnx.checker.check_model(qdq)
    assert _consumer(qdq, "w1_mxfp4_dq").op_type == "QuantizeLinear"
    assert _consumer(qdq, "w2_nvfp4_dq").op_type == "QuantizeLinear"
    assert _initializer(qdq, _consumer(qdq, "w1").input[1]).data_type == (
        onnx.TensorProto.FLOAT
    )
    assert _producer(qdq, _consumer(qdq, "w2").input[1]).op_type == "DequantizeLinear"


@pytest.mark.parametrize(
    "prequantize_constants",
    [
        False,
        pytest.param(
            True,
            marks=pytest.mark.skipif(
                version.parse(onnx.__version__) < version.parse("1.19.0"),
                reason="Storing FP4 constants requires onnx >= 1.19",
            ),
        ),
    ],
)
def test_from_onnx_qdq_rejects_nvfp4(prequantize_constants):
    """Importing floating-point QDQ isn't supported, including NVFP4's FP8 block scales."""
    sim, _, _ = _nvfp4_int8_sim("gemm_transB")
    model = sim.to_onnx_qdq(prequantize_constants=prequantize_constants)

    with pytest.raises(NotImplementedError, match="floating-point") as e:
        QuantizationSimModel.from_onnx_qdq(model, providers=CPU_PROVIDERS)
    assert "weight_nvfp4_dq" in str(e.value)


@pytest.mark.parametrize(
    "prequantize_constants",
    [
        False,
        pytest.param(
            True,
            marks=pytest.mark.skipif(
                version.parse(onnx.__version__) < version.parse("1.19.0"),
                reason="Storing FP4 constants requires onnx >= 1.19",
            ),
        ),
    ],
)
@pytest.mark.parametrize("fp4_format", ["mxfp4", "nvfp4"])
def test_encodings_to_onnx_qdq_fp4_int8(tmp_path, fp4_format, prequantize_constants):
    """
    Given: an exported MXFP4-INT8 or NVFP4-INT8 model and its 2.1.0 encodings
    When: converted to QDQ with encodings_to_onnx_qdq
    Then: the weight goes through the FP4 Q/DQ (stored as FP4 if prequantized), and then
          the INT8 Q/DQ on its alias, which stays a runtime QuantizeLinear
    """
    if fp4_format == "mxfp4":
        sim, _, _ = _mxfp4_int8_sim("gemm_transB")
    else:
        sim, _, _ = _nvfp4_int8_sim("gemm_transB")
    sim.export(str(tmp_path), "model", encoding_version="2.1.0")
    exported = onnx.load(tmp_path / "model.onnx")
    with open(tmp_path / "model.encodings") as f:
        encodings = json.load(f)

    model = encodings_to_onnx_qdq(
        exported, encodings, prequantize_constants=prequantize_constants
    )
    onnx.checker.check_model(model)
    assert next(o.version for o in model.opset_import if o.domain == "") >= 23

    if prequantize_constants:
        assert _initializer(model, "weight_q").data_type == onnx.TensorProto.FLOAT4E2M1
        fp4_dq = _consumer(model, "weight_q")
    else:
        fp4_q = _consumer(model, "weight")
        assert _initializer(model, fp4_q.input[2]).data_type == (
            onnx.TensorProto.FLOAT4E2M1
        )
        fp4_dq = _consumer(model, fp4_q.output[0])
    identity = _consumer(model, fp4_dq.output[0])
    assert identity.op_type == "Identity"
    assert identity.output[0] == f"weight_{fp4_format}"
    int8_q = _consumer(model, identity.output[0])
    assert int8_q.op_type == "QuantizeLinear"
    assert _initializer(model, int8_q.input[2]).data_type == onnx.TensorProto.INT8


@pytest.mark.parametrize(
    "fp4_format, encoding_version",
    [("mxfp4", "2.0.0"), ("mxfp4", "2.1.0"), ("nvfp4", "2.1.0")],
)
@pytest.mark.parametrize("load", ["strict", "non_strict", "set_and_freeze"])
def test_load_fp4_encodings_raises(tmp_path, fp4_format, encoding_version, load):
    """
    Given: the encodings exported for an MXFP4-INT8 or NVFP4-INT8 sim
    When: they are loaded into a sim
    Then: loading fails up front with a clear error naming the FP4 tensors
    """
    if fp4_format == "mxfp4":
        sim, _, _ = _mxfp4_int8_sim("gemm_transB")
    else:
        sim, _, _ = _nvfp4_int8_sim("gemm_transB")
    sim.export(str(tmp_path), "model", encoding_version=encoding_version)
    encodings_path = str(tmp_path / "model.encodings")
    target = QuantizationSimModel(
        onnx.load(tmp_path / "model.onnx"), providers=CPU_PROVIDERS
    )

    with pytest.raises(NotImplementedError, match=r"MXFP4 or NVFP4.*\['weight'\]"):
        if load == "set_and_freeze":
            target.set_and_freeze_param_encodings(encodings_path)
        else:
            load_encodings_to_sim(target, encodings_path, strict=load == "strict")
