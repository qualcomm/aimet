# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

"""Tests of the hessian loss of sequential MSE against the output error the layer computes."""

import io
from functools import partial

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from aimet_onnx.common.defs import QuantScheme
from aimet_onnx.quantsim import (
    QuantizationSimModel,
    set_blockwise_quantization_for_weights,
    set_grouped_blockwise_quantization_for_weights,
)
from aimet_onnx.sequential_mse import seq_mse as seq_mse_module
from aimet_onnx.sequential_mse.progress import SeqMseProgress
from aimet_onnx.sequential_mse.seq_mse import (
    SeqMseParams,
    SequentialMse,
    _remove_session,
    _temporarily_disable_block_grouping,
    _use_min_max_quant_scheme,
)
from aimet_onnx.utils import disable_quantizers

from .models import models_for_tests

NUM_CANDIDATES = 20


@pytest.fixture(autouse=True)
def _seed():
    """Draws the same weights in every run"""
    np.random.seed(0)
    torch.manual_seed(0)


class _Qkv(nn.Module):
    """Three MatMuls reading the same input, like the q/k/v projections of attention"""

    def __init__(self, c_in=16, c_out=8):
        super().__init__()
        self.q_weight = nn.Parameter(torch.randn(c_in, c_out))
        self.k_weight = nn.Parameter(torch.randn(c_in, c_out))
        self.v_weight = nn.Parameter(torch.randn(c_in, c_out))

    def forward(self, x):
        return x @ self.q_weight, x @ self.k_weight, x @ self.v_weight


def _qkv_model():
    buffer = io.BytesIO()
    torch.onnx.export(
        _Qkv().eval(),
        torch.randn(4, 6, 16),
        buffer,
        input_names=["input"],
        output_names=["q", "k", "v"],
        opset_version=20,
        dynamo=False,
    )
    return onnx.load_from_string(buffer.getvalue())


def _inputs(model, num_batches=3):
    rng = np.random.default_rng(1)
    (graph_input,) = model.graph.input
    shape = [d.dim_value for d in graph_input.type.tensor_type.shape.dim]
    return [
        {graph_input.name: rng.standard_normal(shape).astype(np.float32)}
        for _ in range(num_batches)
    ]


_GRANULARITIES = {
    "per_channel": None,
    "bq": partial(
        set_blockwise_quantization_for_weights,
        op_types=("MatMul", "Gemm", "Conv"),
        bitwidth=4,
        symmetric=True,
        block_size=4,
    ),
    "lpbq": partial(
        set_grouped_blockwise_quantization_for_weights,
        op_types=("MatMul", "Gemm", "Conv"),
        bitwidth=4,
        decompressed_bw=8,
        block_size=4,
    ),
}


def _seq_mse(model, inputs, granularity, loss_fn, providers=("CPUExecutionProvider",)):
    sim = QuantizationSimModel(
        model,
        quant_scheme=QuantScheme.post_training_tf,
        default_activation_bw=8,
        default_param_bw=4,
        providers=list(providers),
    )
    if _GRANULARITIES[granularity] is not None:
        _GRANULARITIES[granularity](sim)
    params = SeqMseParams(
        num_batches=None, num_candidates=NUM_CANDIDATES, loss_fn=loss_fn
    )
    return SequentialMse(None, sim, params, inputs)


def _weight_encodings(sim):
    """Frozen [min, max] of every enabled weight quantizer, per weight name."""
    encodings = {}
    for name in sim.param_names:
        quantizer = sim.qc_quantize_op_dict[name]
        if quantizer.enabled and quantizer.get_encodings():
            assert quantizer.is_encoding_frozen(), name
            encodings[name] = np.array(
                [[e.min, e.max] for e in quantizer.get_encodings()]
            )
    return encodings


def _assert_same_encodings_as_mse(
    model, inputs, granularity, providers=("CPUExecutionProvider",)
):
    encodings = {}
    for loss_fn in ("mse", "mse-hessian"):
        seq_mse = _seq_mse(model, inputs, granularity, loss_fn, providers)
        seq_mse.apply_seq_mse_algo()
        encodings[loss_fn] = _weight_encodings(seq_mse.sim)

    assert (
        encodings["mse"] and encodings["mse"].keys() == encodings["mse-hessian"].keys()
    )
    for name, expected in encodings["mse"].items():
        np.testing.assert_allclose(
            encodings["mse-hessian"][name], expected, rtol=1e-6, atol=1e-6
        )


def _candidate_losses_both_ways(
    model, inputs, granularity, providers=("CPUExecutionProvider",)
):
    """
    Candidate losses of the single layer of the model, computed on its outputs (mse) and from
    its weights (hessian), under the same setup apply_seq_mse_algo runs the search in.
    """
    seq_mse = _seq_mse(model, inputs, granularity, "mse-hessian", providers)
    sim = seq_mse.sim
    plan = seq_mse._frontier_plan()
    ((layer,),) = plan.levels
    names = seq_mse._get_quantizer_names_to_optimize(plan)
    progress = SeqMseProgress(
        [[layer.node]], NUM_CANDIDATES, len(inputs), "mse-hessian", []
    )
    sim_inputs = {"input": [sample["input"] for sample in inputs]}

    with (
        _temporarily_disable_block_grouping(sim),
        _use_min_max_quant_scheme([sim.qc_quantize_op_dict[name] for name in names]),
    ):
        sim._compute_param_encodings(overwrite=False)
        with (
            disable_quantizers(sim, seq_mse._get_quantizers_to_be_disabled(names)),
            _remove_session(sim),
        ):
            assert seq_mse._hessian_unsupported_reason(layer) is None
            initial_min_max = {
                layer.node.name: seq_mse._get_min_and_max_for_candidate_selection(layer)
            }
            by_inference = seq_mse._candidate_losses_by_inference(
                seq_mse._ir_model,
                [layer],
                initial_min_max,
                sim_inputs,
                progress,
                F.mse_loss,
            )
            by_hessian = seq_mse._candidate_losses_by_hessian(
                seq_mse._ir_model, [layer], initial_min_max, sim_inputs, progress
            )
    name = layer.node.name
    return torch.stack(by_inference[name]).cpu(), torch.stack(by_hessian[name]).cpu()


_PARITY_MODELS = {
    "matmul": partial(models_for_tests.weight_matmul_model, 32, 16),
    "matmul_transposed": partial(
        models_for_tests.matmul_add_with_transpose, include_perm_attr=True
    ),
    "gemm_transB": partial(
        models_for_tests.weight_gemm_model, 32, 16, transposed_weight=True
    ),
    # Begin pad of the width not a multiple of the stride
    "conv1x1_stride_pad": partial(
        models_for_tests.conv_model,
        weight_shape=(6, 8, 1, 1),
        input_shape=(2, 8, 9, 10),
        output_shape=(2, 6, 5, 6),
        strides=[2, 2],
        pads=[1, 0, 0, 1],
    ),
}


@pytest.mark.parametrize(
    "model_kind, granularity",
    [
        ("matmul", "per_channel"),
        ("matmul", "bq"),
        ("matmul", "lpbq"),
        # Weight stored (C_out, C_in): the per-block loss is not transposed
        ("matmul_transposed", "bq"),
        # Weight stored (C_out, C_in) and read through transB
        ("gemm_transB", "per_channel"),
        # Pixels the 1x1 kernel skips (stride) or reads as padding
        ("conv1x1_stride_pad", "per_channel"),
        ("conv1x1_stride_pad", "bq"),
    ],
)
def test_hessian_matches_mse(model_kind, granularity):
    """
    Given: A single MatMul, Gemm or 1x1 Conv with per-channel, BQ or LPBQ weight quantizers
    When: The candidate losses are computed on the outputs (mse) and from the weights (hessian)
    Then: They have the same layout and values
    When: Sequential MSE is applied with the mse and with the hessian loss
    Then: The frozen weight encodings are the same
    """
    model = _PARITY_MODELS[model_kind]()
    inputs = _inputs(model)

    by_inference, by_hessian = _candidate_losses_both_ways(model, inputs, granularity)
    assert by_hessian.shape == by_inference.shape
    torch.testing.assert_close(by_hessian, by_inference, rtol=1e-4, atol=1e-4)

    _assert_same_encodings_as_mse(model, inputs, granularity)


def test_layers_reading_the_same_input_share_the_hessian(monkeypatch):
    """
    Given: Three MatMuls reading the same input
    When: Sequential MSE is applied with the hessian loss
    Then: The Hessian of the input is built once, and the encodings are those of the mse loss
    """
    model = _qkv_model()
    inputs = _inputs(model)
    built = []
    zeros_hessian = seq_mse_module.zeros_hessian

    def spy(*args):
        built.append(args)
        return zeros_hessian(*args)

    monkeypatch.setattr(seq_mse_module, "zeros_hessian", spy)
    _assert_same_encodings_as_mse(model, inputs, "per_channel")
    assert len(built) == 1


def test_unsupported_layer_falls_back_to_mse(monkeypatch):
    """
    Given: Two Convs with a kernel of 3 followed by a MatMul
    When: Sequential MSE is applied with the hessian loss
    Then: The Conv is scored on its outputs, the MatMul from its weights, and both get the
          encodings of the mse loss
    """
    model = models_for_tests.conv_matmul_model()
    inputs = _inputs(model)
    _assert_same_encodings_as_mse(model, inputs, "per_channel")

    calls = {"inference": [], "hessian": []}

    def spy(kind, method):
        def wrapper(self, model, layers, *args, **kwargs):
            calls[kind].extend(layer.node.name for layer in layers)
            return method(self, model, layers, *args, **kwargs)

        return wrapper

    monkeypatch.setattr(
        SequentialMse,
        "_candidate_losses_by_inference",
        spy("inference", SequentialMse._candidate_losses_by_inference),
    )
    monkeypatch.setattr(
        SequentialMse,
        "_candidate_losses_by_hessian",
        spy("hessian", SequentialMse._candidate_losses_by_hessian),
    )
    _seq_mse(model, inputs, "per_channel", "mse-hessian").apply_seq_mse_algo()
    assert calls == {"inference": ["conv1", "conv2"], "hessian": ["matmul"]}


def test_grouped_conv_is_not_supported():
    """
    Given: A 1x1 Conv with groups, whose output channels each read only some input channels
    When: It is checked for the hessian loss
    Then: It is not supported, since the Hessian covers every input channel
    """
    model = models_for_tests.conv_model(
        weight_shape=(6, 4, 1, 1),
        input_shape=(2, 8, 9, 10),
        output_shape=(2, 6, 9, 10),
        group=2,
    )
    seq_mse = _seq_mse(model, _inputs(model, 1), "per_channel", "mse-hessian")
    ((layer,),) = seq_mse._frontier_plan().levels
    assert seq_mse._hessian_unsupported_reason(layer) == "groups"


@pytest.mark.cuda
def test_hessian_matches_mse_on_cuda():
    """
    Given: A sim with LPBQ weight quantizers on the CUDA execution provider
    When: The candidate losses are computed on the outputs (mse) and from the weights (hessian)
    Then: They have the same values, since both quantize the weight with the sim's CUDA kernel
    When: Sequential MSE is applied with the mse and with the hessian loss
    Then: The frozen weight encodings are the same
    """
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        pytest.skip("CUDA EP not available")
    model = models_for_tests.matmul_add_with_transpose(include_perm_attr=True)
    inputs = _inputs(model)
    # TF32 matmuls in the CUDA EP would make the mse loss on the outputs too coarse to tell
    # apart neighbouring candidates, so it is turned off for an exact reference
    providers = (("CUDAExecutionProvider", {"use_tf32": 0}), "CPUExecutionProvider")

    by_inference, by_hessian = _candidate_losses_both_ways(
        model, inputs, "lpbq", providers
    )
    torch.testing.assert_close(by_hessian, by_inference, rtol=1e-5, atol=1e-5)

    _assert_same_encodings_as_mse(model, inputs, "lpbq", providers)
