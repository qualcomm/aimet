# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

from unittest import mock

import numpy as np
import onnx
import pytest
from onnx import helper, numpy_helper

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

    assert sim._mxfp4_param_encodings == {"weight": expected_encoding}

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

    assert sim._mxfp4_param_encodings == {"w1": expected}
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

    assert sim._mxfp4_param_encodings == {"w1": expected}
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
    assert sim._mxfp4_param_encodings == {}
    for name, state in states.items():
        assert _quantizer_state(sim.qc_quantize_op_dict[name]) == state


def test_set_mxfp4_int8_for_params_block_size_must_match():
    """An MXFP4 weight with blocks of 32 isn't MXFP4 with blocks of 64."""
    model = models_for_tests.weight_matmul_model(128, 24)
    _make_mxfp4(model, "weight", 1, 0, block_size=32)
    sim = QuantizationSimModel(model, providers=CPU_PROVIDERS)

    set_mxfp4_int8_for_params(sim, block_size=64, op_types="MatMul")
    assert sim._mxfp4_param_encodings == {}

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
    assert sim._mxfp4_param_encodings == {}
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
    assert sim._mxfp4_param_encodings == {}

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
