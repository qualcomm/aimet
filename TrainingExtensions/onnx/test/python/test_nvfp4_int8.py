# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

from unittest import mock

import numpy as np
import pytest
from onnx import numpy_helper

from aimet_onnx import qtype, quantsim
from aimet_onnx._encoding import _MXFP4Encoding, _NVFP4Encoding
from aimet_onnx._nvfp4 import snap_to_nvfp4
from aimet_onnx.quantsim import (
    QuantizationSimModel,
    set_lpbq_for_params,
    set_mxfp4_int8_for_params,
    set_nvfp4_int8_for_params,
)
from aimet_onnx.utils import make_dummy_input

from .models import models_for_tests
from .test_mxfp4_int8 import (
    CPU_PROVIDERS,
    _LAYOUTS,
    _gemm_with_bias_model,
    _initializer,
    _make_mxfp4,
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


def test_export_nvfp4_int8_not_supported_yet(tmp_path):
    model = models_for_tests.weight_matmul_model(64, 24)
    _make_nvfp4(model, "weight", 1, 0)
    sim = QuantizationSimModel(model, providers=CPU_PROVIDERS)
    set_nvfp4_int8_for_params(sim, op_types="MatMul")
    sim.compute_encodings([make_dummy_input(model)])

    with pytest.raises(NotImplementedError, match="NVFP4"):
        sim.to_onnx_qdq()
    with pytest.raises(NotImplementedError, match="NVFP4"):
        sim.export(str(tmp_path), "model", encoding_version="2.0.0")
