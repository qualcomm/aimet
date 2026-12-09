# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

import json
from unittest import mock

import numpy as np
import onnx
import pytest
from onnx import helper, numpy_helper
from packaging import version

from aimet_onnx import QSpec, qtype, quantsim
from aimet_onnx._mxfp4 import snap_to_mxfp4
from aimet_onnx.quantsim import (
    QuantizationSimModel,
    set_lpbq_for_params,
    set_mxfp4_int8_for_params,
)
from aimet_onnx.utils import make_dummy_input

from .models import models_for_tests
from .models.models_for_tests import make_model

CPU_PROVIDERS = ["CPUExecutionProvider"]


def _initializer(model: onnx.ModelProto, name: str) -> onnx.TensorProto:
    return next(init for init in model.graph.initializer if init.name == name)


def _make_mxfp4(model, name, channel_axis, block_axis, block_size=32, seed=0):
    """Replace initializer ``name`` with an MXFP4 weight; return its MXFP4 encoding."""
    init = _initializer(model, name)
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(tuple(init.dims)).astype(np.float32)
    encoding, w_mxfp4, _ = snap_to_mxfp4(w, channel_axis, block_axis, block_size)
    init.CopyFrom(numpy_helper.from_array(w_mxfp4, name))
    return encoding


def _two_matmul_model(features=64):
    """input -> MatMul(w1) -> MatMul(w2) -> output"""
    rng = np.random.default_rng(0)
    graph = helper.make_graph(
        [
            helper.make_node("MatMul", ["input", "w1"], ["hidden"], name="matmul1"),
            helper.make_node("MatMul", ["hidden", "w2"], ["output"], name="matmul2"),
        ],
        "two_matmuls",
        inputs=[
            helper.make_tensor_value_info(
                "input", onnx.TensorProto.FLOAT, [1, features]
            )
        ],
        outputs=[
            helper.make_tensor_value_info(
                "output", onnx.TensorProto.FLOAT, [1, features]
            )
        ],
        initializer=[
            numpy_helper.from_array(
                rng.standard_normal((features, features)).astype(np.float32), name
            )
            for name in ("w1", "w2")
        ],
    )
    return make_model(graph)


def _gemm_with_bias_model(in_features=64, out_features=24):
    rng = np.random.default_rng(0)
    graph = helper.make_graph(
        [
            helper.make_node(
                "Gemm", ["input", "weight", "bias"], ["output"], name="gemm", transB=1
            )
        ],
        "gemm_bias",
        inputs=[
            helper.make_tensor_value_info(
                "input", onnx.TensorProto.FLOAT, [1, in_features]
            )
        ],
        outputs=[
            helper.make_tensor_value_info(
                "output", onnx.TensorProto.FLOAT, [1, out_features]
            )
        ],
        initializer=[
            numpy_helper.from_array(
                rng.standard_normal((out_features, in_features)).astype(np.float32),
                "weight",
            ),
            numpy_helper.from_array(
                rng.standard_normal(out_features).astype(np.float32), "bias"
            ),
        ],
    )
    return make_model(graph)


def _sim_with_int4_params(model):
    """
    Sim whose weight quantizers are per-tensor asymmetric INT4, unlike the default config's
    per-channel symmetric INT8, so that reaching per-channel symmetric INT8 proves a change.
    """
    sim = QuantizationSimModel(model, providers=CPU_PROVIDERS)
    for name in sim.param_names:
        sim.qc_quantize_op_dict[name].set_qspec(
            QSpec.per_tensor("int4", symmetric=False)
        )
    return sim


def _quantizer_state(qtzr):
    info = qtzr.quant_info
    return (
        qtzr.precision(),
        info.usePerChannelMode,
        info.channelAxis,
        info.blockSize,
        info.useSymmetricEncoding,
    )


# (model builder, op type, channel axis, block axis) of each supported weight layout
_LAYOUTS = {
    "matmul": (lambda: models_for_tests.weight_matmul_model(64, 24), "MatMul", 1, 0),
    "gemm": (lambda: models_for_tests.weight_gemm_model(64, 24), "Gemm", 1, 0),
    "gemm_transB": (
        lambda: models_for_tests.weight_gemm_model(64, 24, transposed_weight=True),
        "Gemm",
        0,
        1,
    ),
    "conv": (
        lambda: models_for_tests.conv_model((8, 64, 3, 3), [1, 64, 6, 6], [1, 8, 4, 4]),
        "Conv",
        0,
        1,
    ),
}


@pytest.mark.parametrize("layout", _LAYOUTS)
def test_set_mxfp4_int8_for_params(layout):
    """
    Given: a model whose weight is already MXFP4
    When: set_mxfp4_int8_for_params is called
    Then: the weight's MXFP4 encoding is recovered and recorded, the weight is left
          unchanged, and its quantizer becomes per-channel symmetric INT8
    """
    build, op_type, channel_axis, block_axis = _LAYOUTS[layout]
    model = build()
    expected_encoding = _make_mxfp4(model, "weight", channel_axis, block_axis)
    weight_before = numpy_helper.to_array(_initializer(model, "weight")).copy()

    sim = _sim_with_int4_params(model)
    assert _quantizer_state(sim.qc_quantize_op_dict["weight"])[:2] == (
        qtype.int(4),
        False,
    )
    set_mxfp4_int8_for_params(sim, block_size=32, op_types={op_type})

    assert sim._fp4_param_encodings == {"weight": expected_encoding}

    weight_after = numpy_helper.to_array(_initializer(sim.model.model, "weight"))
    np.testing.assert_array_equal(weight_after, weight_before)

    qtzr = sim.qc_quantize_op_dict["weight"]
    assert _quantizer_state(qtzr) == (qtype.int(8), True, channel_axis, 0, True)

    sim.compute_encodings([make_dummy_input(sim.model.model)])
    num_channels = weight_before.shape[channel_axis]
    assert len(qtzr.get_encodings()) == num_channels


def test_set_mxfp4_int8_for_params_nodes_to_include():
    model = _two_matmul_model()
    expected = _make_mxfp4(model, "w1", 1, 0)
    _make_mxfp4(model, "w2", 1, 0, seed=1)
    sim = _sim_with_int4_params(model)
    w2_state = _quantizer_state(sim.qc_quantize_op_dict["w2"])

    set_mxfp4_int8_for_params(sim, nodes_to_include={"matmul1"})

    assert sim._fp4_param_encodings == {"w1": expected}
    assert _quantizer_state(sim.qc_quantize_op_dict["w1"])[:2] == (qtype.int(8), True)
    assert _quantizer_state(sim.qc_quantize_op_dict["w2"]) == w2_state


def test_set_mxfp4_int8_for_params_skips_weights_not_mxfp4():
    """
    Given: two weights, of which only w1 is MXFP4
    When: both are selected by op type, without strict
    Then: w1 is set to MXFP4-INT8, and w2 is skipped with a warning naming it, since
          selecting by op type usually covers more weights than the MXFP4 ones
    """
    model = _two_matmul_model()
    expected = _make_mxfp4(model, "w1", 1, 0)  # w2 keeps its random float values
    sim = _sim_with_int4_params(model)
    w2_state = _quantizer_state(sim.qc_quantize_op_dict["w2"])

    with mock.patch.object(quantsim.logger, "warning") as warning:
        set_mxfp4_int8_for_params(sim, op_types="MatMul")

    assert sim._fp4_param_encodings == {"w1": expected}
    assert _quantizer_state(sim.qc_quantize_op_dict["w1"])[:2] == (qtype.int(8), True)
    assert _quantizer_state(sim.qc_quantize_op_dict["w2"]) == w2_state
    (message, *args), _ = warning.call_args
    assert "w2" in message % tuple(args) and "w1" not in message % tuple(args)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"op_types": "MatMul", "strict": True},
        {"nodes_to_include": {"matmul1", "matmul2"}},
    ],
    ids=["strict", "nodes_to_include"],
)
def test_set_mxfp4_int8_for_params_raises_if_weight_not_mxfp4(kwargs):
    """
    Given: two weights, of which only w1 is MXFP4
    When: both are set to MXFP4-INT8 with strict=True, or by name
    Then: it raises, naming w2, and neither quantizer is changed
    """
    model = _two_matmul_model()
    _make_mxfp4(model, "w1", 1, 0)
    sim = QuantizationSimModel(model, providers=CPU_PROVIDERS)
    states = {
        name: _quantizer_state(sim.qc_quantize_op_dict[name]) for name in ("w1", "w2")
    }

    with pytest.raises(ValueError, match="w2") as e:
        set_mxfp4_int8_for_params(sim, **kwargs)

    assert "w1" not in str(e.value)
    assert sim._fp4_param_encodings == {}
    for name, state in states.items():
        assert _quantizer_state(sim.qc_quantize_op_dict[name]) == state


def test_set_mxfp4_int8_for_params_block_size_must_match():
    """An MXFP4 weight with blocks of 32 isn't MXFP4 with blocks of 64."""
    model = models_for_tests.weight_matmul_model(128, 24)
    _make_mxfp4(model, "weight", 1, 0, block_size=32)
    sim = QuantizationSimModel(model, providers=CPU_PROVIDERS)

    set_mxfp4_int8_for_params(sim, block_size=64, op_types="MatMul")
    assert sim._fp4_param_encodings == {}

    with pytest.raises(ValueError, match="block_size=64"):
        set_mxfp4_int8_for_params(sim, block_size=64, op_types="MatMul", strict=True)


def test_set_mxfp4_int8_for_params_incompatible_shape():
    """
    Input channels not divisible by block_size are skipped when selecting by op type,
    and raise when the node is named explicitly or strict=True.
    """
    model = models_for_tests.weight_matmul_model(48, 24)
    sim = QuantizationSimModel(model, providers=CPU_PROVIDERS)
    state = _quantizer_state(sim.qc_quantize_op_dict["weight"])

    set_mxfp4_int8_for_params(sim, block_size=32, op_types="MatMul")
    assert sim._fp4_param_encodings == {}
    assert _quantizer_state(sim.qc_quantize_op_dict["weight"]) == state

    with pytest.raises(ValueError, match="blocks of 32"):
        set_mxfp4_int8_for_params(sim, block_size=32, op_types="MatMul", strict=True)
    with pytest.raises(ValueError, match="blocks of 32"):
        set_mxfp4_int8_for_params(sim, block_size=32, nodes_to_include={"matmul"})


def test_set_mxfp4_int8_for_params_unsupported_op_type():
    model = models_for_tests.conv_model(
        (64, 8, 3, 3), [1, 64, 6, 6], [1, 8, 8, 8], transpose=True
    )
    sim = QuantizationSimModel(model, providers=CPU_PROVIDERS)

    set_mxfp4_int8_for_params(sim, op_types="ConvTranspose")
    assert sim._fp4_param_encodings == {}

    with pytest.raises(ValueError, match="ConvTranspose is not supported"):
        set_mxfp4_int8_for_params(sim, nodes_to_include={"conv"})


def test_set_mxfp4_int8_for_params_bias_is_per_channel():
    """As for LPBQ, the bias quantizer follows the weight to per-channel."""
    model = _gemm_with_bias_model()
    _make_mxfp4(model, "weight", 0, 1)
    sim = _sim_with_int4_params(model)
    assert not sim.qc_quantize_op_dict["bias"].quant_info.usePerChannelMode

    set_mxfp4_int8_for_params(sim, op_types="Gemm")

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
    """MXFP4-INT8 and LPBQ share the same node selection rules."""
    sim = QuantizationSimModel(
        models_for_tests.weight_matmul_model(64, 24), providers=CPU_PROVIDERS
    )
    with pytest.raises(error):
        set_mxfp4_int8_for_params(sim, **kwargs)
    with pytest.raises(error):
        set_lpbq_for_params(sim, 4, 32, **kwargs)


@pytest.mark.parametrize("layout", _LAYOUTS)
def test_int8_stage_is_exact_on_mxfp4_weights(layout):
    """
    Where an INT8 grid holds an MXFP4 channel exactly, the INT8 stage uses that grid
    instead of min/max (amax / 127), so it doesn't move the MXFP4 values. Gaussian weights
    always fit, since their block scales span few octaves.
    """
    build, op_type, channel_axis, block_axis = _LAYOUTS[layout]
    model = build()
    _make_mxfp4(model, "weight", channel_axis, block_axis)
    weight = numpy_helper.to_array(_initializer(model, "weight")).copy()
    sim = QuantizationSimModel(model, providers=CPU_PROVIDERS)
    set_mxfp4_int8_for_params(sim, op_types=op_type)

    sim.compute_encodings([make_dummy_input(sim.model.model)])

    qtzr = sim.qc_quantize_op_dict["weight"]
    np.testing.assert_array_equal(qtzr.quantize_dequantize(weight.copy()), weight)


def test_int8_stage_falls_back_to_min_max():
    """A channel whose block scales span too many octaves keeps its min/max scale."""
    model = models_for_tests.weight_gemm_model(64, 8, transposed_weight=True)
    init = _initializer(model, "weight")
    w = np.random.default_rng(0).standard_normal((8, 64)).astype(np.float32)
    w[0, :32] *= 64  # channel 0: blocks 6 octaves apart
    _, w_mxfp4, _ = snap_to_mxfp4(w, 0, 1, 32)
    init.CopyFrom(numpy_helper.from_array(w_mxfp4, "weight"))

    reference = QuantizationSimModel(model, providers=CPU_PROVIDERS)
    reference.compute_encodings([make_dummy_input(model)])
    min_max_deltas = [
        e.delta for e in reference.qc_quantize_op_dict["weight"].get_encodings()
    ]

    sim = QuantizationSimModel(model, providers=CPU_PROVIDERS)
    set_mxfp4_int8_for_params(sim, op_types="Gemm")
    sim.compute_encodings([make_dummy_input(model)])
    qtzr = sim.qc_quantize_op_dict["weight"]
    deltas = [e.delta for e in qtzr.get_encodings()]

    assert deltas[0] == min_max_deltas[0]
    assert all(d != m for d, m in zip(deltas[1:], min_max_deltas[1:]))
    changed = qtzr.quantize_dequantize(w_mxfp4.copy()) != w_mxfp4
    assert changed[0].any() and not changed[1:].any()


def _mxfp4_int8_sim(layout, block_size=32):
    build, op_type, channel_axis, block_axis = _LAYOUTS[layout]
    model = build()
    encoding = _make_mxfp4(model, "weight", channel_axis, block_axis, block_size)
    weight = numpy_helper.to_array(_initializer(model, "weight")).copy()
    sim = QuantizationSimModel(model, providers=CPU_PROVIDERS)
    set_mxfp4_int8_for_params(sim, block_size=block_size, op_types=op_type)
    sim.compute_encodings([make_dummy_input(sim.model.model)])
    return sim, encoding, weight


def _consumer(model: onnx.ModelProto, tensor_name: str) -> onnx.NodeProto:
    (node,) = [node for node in model.graph.node if tensor_name in node.input]
    return node


def _constant(model: onnx.ModelProto, name: str) -> np.ndarray:
    return numpy_helper.to_array(_initializer(model, name))


@pytest.mark.parametrize("layout", _LAYOUTS)
def test_to_onnx_qdq_mxfp4_int8(layout):
    """
    When: an MXFP4-INT8 sim is exported to ONNX QDQ
    Then: the weight stays on the MXFP4 grid and feeds an MXFP4 Q/DQ, followed by the
          per-channel INT8 Q/DQ, as in aimet-torch's export
    """
    sim, mxfp4_encoding, weight = _mxfp4_int8_sim(layout)
    qtzr = sim.qc_quantize_op_dict["weight"]

    model = sim.to_onnx_qdq()
    onnx.checker.check_model(model)

    assert next(o.version for o in model.opset_import if o.domain == "") >= 23
    assert not any(node.op_type == "Identity" for node in model.graph.node)
    np.testing.assert_array_equal(_constant(model, "weight"), weight)

    fp4_q = _consumer(model, "weight")
    fp4_dq = _consumer(model, fp4_q.output[0])
    int8_q = _consumer(model, fp4_dq.output[0])
    int8_dq = _consumer(model, int8_q.output[0])
    assert [n.op_type for n in (fp4_q, fp4_dq, int8_q, int8_dq)] == [
        "QuantizeLinear",
        "DequantizeLinear",
        "QuantizeLinear",
        "DequantizeLinear",
    ]

    fp4_attrs = {a.name: onnx.helper.get_attribute_value(a) for a in fp4_q.attribute}
    assert fp4_attrs == {"axis": mxfp4_encoding.block_axis, "block_size": 32}
    np.testing.assert_array_equal(
        _constant(model, fp4_q.input[1]), mxfp4_encoding.scale
    )
    assert _initializer(model, fp4_q.input[2]).data_type == onnx.TensorProto.FLOAT4E2M1

    int8_attrs = {a.name: onnx.helper.get_attribute_value(a) for a in int8_q.attribute}
    assert int8_attrs == {"axis": mxfp4_encoding.channel_axis}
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
def test_to_onnx_qdq_mxfp4_int8_prequantized():
    """
    When: exported with prequantize_constants
    Then: the weight is stored as FP4 and dequantized, and the INT8 QDQ stays a runtime
          QuantizeLinear on that, since its input isn't a constant
    """
    sim, mxfp4_encoding, weight = _mxfp4_int8_sim("gemm_transB")

    model = sim.to_onnx_qdq(prequantize_constants=True)
    onnx.checker.check_model(model)

    weight_q = _initializer(model, "weight_q")
    assert weight_q.data_type == onnx.TensorProto.FLOAT4E2M1
    fp4_dq = _consumer(model, "weight_q")
    int8_q = _consumer(model, fp4_dq.output[0])
    int8_dq = _consumer(model, int8_q.output[0])
    assert [n.op_type for n in (fp4_dq, int8_q, int8_dq)] == [
        "DequantizeLinear",
        "QuantizeLinear",
        "DequantizeLinear",
    ]

    # The stored FP4 values dequantize back to the MXFP4 weight exactly
    codes = numpy_helper.to_array(weight_q).astype(np.float32)
    scale = np.repeat(mxfp4_encoding.scale, 32, axis=1)
    np.testing.assert_array_equal(codes * scale, weight)


@pytest.mark.parametrize("encoding_version", ["2.0.0", "2.1.0"])
def test_export_mxfp4_int8_encodings(tmp_path, encoding_version):
    """
    When: an MXFP4-INT8 sim is exported
    Then: as in aimet-torch, the model routes the weight through an Identity alias. The
          weight carries its MXFP4 encoding and the alias its signed INT8 encoding.
    """
    sim, mxfp4_encoding, weight = _mxfp4_int8_sim("gemm_transB")
    qtzr = sim.qc_quantize_op_dict["weight"]

    sim.export(str(tmp_path), "model", encoding_version=encoding_version)

    model = onnx.load(tmp_path / "model.onnx")
    onnx.checker.check_model(model)
    identity = _consumer(model, "weight")
    assert identity.op_type == "Identity"
    assert identity.output[0] == "weight_mxfp4"
    assert _consumer(model, "weight_mxfp4").op_type == "Gemm"
    np.testing.assert_array_equal(_constant(model, "weight"), weight)

    with open(tmp_path / "model.encodings") as f:
        encodings = {e["name"]: e for e in json.load(f)["encodings"]}

    assert encodings["weight"] == {
        "name": "weight",
        **mxfp4_encoding.to_qnn_encoding_dict("2.0.0"),
    }
    int8 = encodings["weight_mxfp4"]
    assert int8["output_dtype"] == "int8"
    assert int8["axis"] == 0
    np.testing.assert_allclose(
        int8["y_scale"], [e.delta for e in qtzr.get_encodings()], rtol=1e-6
    )


@pytest.mark.parametrize("encoding_version", ["0.6.1", "1.0.0"])
def test_export_mxfp4_int8_legacy_encoding_version(tmp_path, encoding_version):
    sim, _, _ = _mxfp4_int8_sim("matmul")
    with pytest.raises(RuntimeError, match="2.0.0"):
        sim.export(str(tmp_path), "model", encoding_version=encoding_version)


def test_export_mxfp4_with_int8_disabled(tmp_path):
    """With its INT8 quantizer disabled, an MXFP4 weight exports as MXFP4 only."""
    sim, mxfp4_encoding, _ = _mxfp4_int8_sim("gemm_transB")
    sim.qc_quantize_op_dict["weight"].enabled = False

    sim.export(str(tmp_path), "model", encoding_version="2.0.0")
    model = onnx.load(tmp_path / "model.onnx")
    assert not any(node.op_type == "Identity" for node in model.graph.node)
    with open(tmp_path / "model.encodings") as f:
        encodings = {e["name"]: e for e in json.load(f)["encodings"]}
    assert encodings["weight"]["output_dtype"] == "float4e2m1"
    assert "weight_mxfp4" not in encodings

    qdq = sim.to_onnx_qdq()
    fp4_q = _consumer(qdq, "weight")
    fp4_dq = _consumer(qdq, fp4_q.output[0])
    assert _consumer(qdq, fp4_dq.output[0]).op_type == "Gemm"
    np.testing.assert_array_equal(_constant(qdq, fp4_q.input[1]), mxfp4_encoding.scale)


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
def test_from_onnx_qdq_rejects_mxfp4(prequantize_constants):
    """Importing floating-point QDQ isn't supported, so it fails up front with a clear error."""
    sim, _, _ = _mxfp4_int8_sim("gemm_transB")
    model = sim.to_onnx_qdq(prequantize_constants=prequantize_constants)

    with pytest.raises(NotImplementedError, match="floating-point") as e:
        QuantizationSimModel.from_onnx_qdq(model, providers=CPU_PROVIDERS)
    assert "weight_mxfp4_dq" in str(e.value)


def test_from_onnx_qdq_rejects_fp8():
    model = models_for_tests.weight_matmul_model(64, 24)
    sim = QuantizationSimModel(
        model, param_type="float8e4m3fn", providers=CPU_PROVIDERS
    )
    sim.compute_encodings([make_dummy_input(sim.model.model)])

    with pytest.raises(NotImplementedError, match="floating-point"):
        QuantizationSimModel.from_onnx_qdq(sim.to_onnx_qdq(), providers=CPU_PROVIDERS)
