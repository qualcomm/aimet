# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

import os
import copy
import shutil
import warnings
import logging
from unittest.mock import Mock, patch
import ml_dtypes
import numpy as np
import onnxruntime as ort
import torch
import torch._dynamo
import onnx
from onnx import numpy_helper, load_model
import onnx_ir
import onnx_ir.passes.common
import tempfile
import pytest

import aimet_onnx
from aimet_onnx import QuantizationSimModel
from aimet_onnx.quantsim import _quantize_subgraphs_enabled
from aimet_onnx.common.onnx._utils import _iterate_graphs_recursive
from aimet_onnx.common import libpymo
from aimet_onnx.common.quantsim import calculate_delta_offset
from aimet_onnx.adascale.adascale_optimizer import (
    AdaScale,
    adascale_model_config_dict,
)

from aimet_onnx.adascale.quantizer import (
    _BatchedWeightQdq,
    add_qlinear_layers,
    QuantizedLinear,
    AdaScaleLinearWeightQdq,
    AdaScaleConvWeightQdq,
    WeightQdq,
    get_adascale_trainable_params,
    QuantizedConv2d,
)
from aimet_onnx.llm_topology import (
    analyze_llm_topology,
    LlmTopology,
)
from aimet_onnx.adascale.model_converter import (
    get_pt_block,
    required_block_inputs,
    _retarget_fp16_casts_to_bf16,
    upcast_fp16_block_to_bf16,
)
from .models import models_for_tests
from .utils import (
    add_genai_tests_path,
    export_onnx,
    force_random_weight_init,
    offline_hf_configs,
    sample_prefill_inputs,
)
from .models.style_decoders import (
    _VOCAB,
    _export_decoder_with_ids,
    _export_gemma4_shared_kv_decoder,
    Gemma4StyleDecoder,
    LlamaStyleDecoder,
    STRUCTURAL_MODEL_TYPE,
)

# TODO: Move block definitions to a util file
from .test_llm_topology_integration import (
    _block_topology_params,
    _build_block_topology_model,
    _detect_from_config,
)


class ModelWithLinears(torch.nn.Module):
    def __init__(self):
        super(ModelWithLinears, self).__init__()

        self.layer1 = torch.nn.Linear(64, 32)
        self.relu1 = torch.nn.ReLU()
        self.dropout = torch.nn.Dropout()
        self.layer2 = torch.nn.Linear(32, 64)

    def forward(self, x):
        x = self.relu1(self.layer1(x))
        x = self.dropout(x)
        return self.layer2(x)


class ModelWithConvs(torch.nn.Module):
    def __init__(self):
        super(ModelWithConvs, self).__init__()

        self.layer1 = torch.nn.Conv2d(64, 32, (3, 3))
        self.relu1 = torch.nn.ReLU()
        self.dropout = torch.nn.Dropout()
        self.layer2 = torch.nn.Conv2d(32, 64, (3, 3))

    def forward(self, x):
        x = self.relu1(self.layer1(x))
        x = self.dropout(x)
        return self.layer2(x)


class ModelWithConsecutiveLinearBlocks(torch.nn.Module):
    def __init__(self):
        super(ModelWithConsecutiveLinearBlocks, self).__init__()
        self.blocks = torch.nn.ModuleList(ModelWithLinears() for _ in range(2))
        self.softmax = torch.nn.Softmax(dim=1)

    def forward(self, x):
        for linear_block in self.blocks:
            x = linear_block(x)
        x = self.softmax(x)
        return x


class ModelWithConsecutiveConvBlocks(torch.nn.Module):
    def __init__(self):
        super(ModelWithConsecutiveConvBlocks, self).__init__()
        self.blocks = torch.nn.ModuleList(ModelWithConvs() for _ in range(2))
        self.softmax = torch.nn.Softmax(dim=1)

    def forward(self, x):
        for linear_block in self.blocks:
            x = linear_block(x)
        x = self.softmax(x)
        return x


def _make_quantizer_map(model):
    return {
        name: Mock(
            bitwidth=4,
            get_encodings=Mock(return_value=None),
            is_encoding_frozen=Mock(return_value=False),
        )
        for name, module in model.named_modules()
        if isinstance(module, (torch.nn.Linear, torch.nn.Conv2d))
    }


class TestRetargetFp16CastsToBf16:
    """Unit tests for ``_retarget_fp16_casts_to_bf16``, the context manager
    that fixes the fp16 AdaScale accuracy collapse: it temporarily retargets
    any ONNX ``Cast(to=FLOAT16)`` node to ``BFLOAT16`` before onnx2torch
    conversion (so the converted module never produces an fp16 tensor that
    could leak into elementwise ops autocast doesn't cover), then restores
    the ONNX node to ``FLOAT16`` on exit.
    """

    @staticmethod
    def _make_model(cast_targets):
        nodes = []
        graph_inputs = []
        graph_outputs = []
        for i, target in enumerate(cast_targets):
            x = onnx_ir.Value(name=f"x{i}")
            node = onnx_ir.node("Cast", inputs=[x], attributes={"to": target})
            nodes.append(node)
            graph_inputs.append(x)
            graph_outputs.append(node.outputs[0])
        graph = onnx_ir.Graph(
            graph_inputs, graph_outputs, nodes=nodes, opset_imports={"": 18}
        )
        return onnx_ir.Model(graph, ir_version=9)

    def test_retargets_fp16_casts_to_bf16_within_context(self):
        from onnx import TensorProto

        model = self._make_model([TensorProto.FLOAT16, TensorProto.FLOAT])
        with _retarget_fp16_casts_to_bf16(model):
            targets = [node.attributes["to"].value for node in model.graph.all_nodes()]
        assert TensorProto.BFLOAT16 in targets
        assert TensorProto.FLOAT in targets  # non-fp16 cast left alone

    def test_restores_fp16_targets_on_exit(self):
        from onnx import TensorProto

        model = self._make_model([TensorProto.FLOAT16])
        with _retarget_fp16_casts_to_bf16(model):
            pass
        cast_node = next(node for node in model.graph.all_nodes())
        assert cast_node.attributes["to"].value == TensorProto.FLOAT16

    def test_restores_fp16_targets_even_on_exception(self):
        from onnx import TensorProto

        model = self._make_model([TensorProto.FLOAT16])
        with pytest.raises(RuntimeError):
            with _retarget_fp16_casts_to_bf16(model):
                raise RuntimeError("boom")
        cast_node = next(node for node in model.graph.all_nodes())
        assert cast_node.attributes["to"].value == TensorProto.FLOAT16


class TestUpcastFp16BlockToBf16:
    """Unit tests for ``upcast_fp16_block_to_bf16``, the shared helper any
    per-block training technique (not just AdaScale) can call after
    ``get_pt_block()`` to train an fp16 block in bf16.
    """

    @staticmethod
    def _input_lists(dtype, n_lists=2, n_batches=2):
        return [
            [[torch.randn(2, 2).to(dtype=dtype)] for _ in range(n_batches)]
            for _ in range(n_lists)
        ]

    def test_fp16_block_and_inputs_are_upcast_to_bf16(self):
        block = torch.nn.Linear(2, 2).to(dtype=torch.float16)
        fp_inputs, quant_inputs = self._input_lists(torch.float16)

        new_block, (new_fp, new_quant), _ = upcast_fp16_block_to_bf16(
            block, torch.device("cpu"), fp_inputs, quant_inputs
        )

        assert new_block.weight.dtype is torch.bfloat16
        assert all(t.dtype is torch.bfloat16 for batch in new_fp for t in batch)
        assert all(t.dtype is torch.bfloat16 for batch in new_quant for t in batch)

    def test_fp32_block_is_left_untouched(self):
        block = torch.nn.Linear(2, 2)
        fp_inputs, quant_inputs = self._input_lists(torch.float32)

        new_block, (new_fp, new_quant), _ = upcast_fp16_block_to_bf16(
            block, torch.device("cpu"), fp_inputs, quant_inputs
        )

        assert new_block is block
        assert new_block.weight.dtype is torch.float32
        assert new_fp is fp_inputs
        assert new_quant is quant_inputs

    def test_autocast_ctx_is_a_reusable_factory(self):
        block = torch.nn.Linear(2, 2).to(dtype=torch.float16)
        fp_inputs, quant_inputs = self._input_lists(torch.float16)

        new_block, _, autocast_ctx = upcast_fp16_block_to_bf16(
            block, torch.device("cpu"), fp_inputs, quant_inputs
        )

        for _ in range(2):  # must support being entered more than once
            with autocast_ctx():
                out = new_block(torch.randn(2, 2, dtype=torch.bfloat16))
                assert out.dtype is torch.bfloat16

    def test_autocast_ctx_is_a_noop_for_non_fp16_blocks(self):
        block = torch.nn.Linear(2, 2)

        _, _, autocast_ctx = upcast_fp16_block_to_bf16(block, torch.device("cpu"))

        with autocast_ctx():
            out = block(torch.randn(2, 2))
            assert out.dtype is torch.float32

    def test_non_float16_input_tensors_are_left_untouched(self):
        block = torch.nn.Linear(2, 2).to(dtype=torch.float16)
        int_inputs = [[torch.zeros(2, dtype=torch.int64)]]

        _, (new_int_inputs,), _ = upcast_fp16_block_to_bf16(
            block, torch.device("cpu"), int_inputs
        )

        assert new_int_inputs[0][0].dtype is torch.int64


class TestAdascaleQuantizer:
    @pytest.mark.parallel
    def test_quantized_conv2d(self):
        x = torch.randn(1, 4, 32, 32)
        module = torch.nn.Conv2d(
            in_channels=4,
            out_channels=8,
            kernel_size=3,
            padding=2,
            dilation=2,
            groups=2,
        )
        qmodule = add_qlinear_layers(module, _make_quantizer_map(module))
        assert isinstance(qmodule, QuantizedConv2d)
        assert isinstance(qmodule.param_quantizers["weight"], AdaScaleConvWeightQdq)
        # Check to run the op and see if it runs without failures
        out = qmodule(x)
        attrs = [
            "in_channels",
            "out_channels",
            "kernel_size",
            "stride",
            "padding",
            "dilation",
            "groups",
            "bias",
        ]
        for attr in attrs:
            val1 = getattr(module, attr)
            val2 = getattr(qmodule, attr)
            if isinstance(val1, torch.Tensor) and isinstance(val2, torch.Tensor):
                assert torch.equal(val1, val2)
            else:
                assert val1 == val2

    @pytest.mark.parallel
    def test_quantizer_backprop(self):
        class TwoLayerModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                # input_size is hardcoded to 10
                self.linear1 = torch.nn.Linear(10, 20)
                self.relu = torch.nn.ReLU()
                # hidden_size is hardcoded to 20, output_size is hardcoded to 5
                self.linear2 = torch.nn.Linear(20, 5)

            def forward(self, x):
                x = self.linear1(x)
                x = self.relu(x)
                x = self.linear2(x)
                return x

        model = TwoLayerModel()
        input_shape = (10, 10)
        input_tensor = torch.rand(*input_shape)
        orig_out = model(input_tensor).detach()

        model = add_qlinear_layers(model, _make_quantizer_map(model))
        temp = model(input_tensor)

        all_beta_gamma_parameters, all_scale_parameters = get_adascale_trainable_params(
            model
        )

        for m in model.parameters():
            m.requires_grad = False

        for p in all_scale_parameters + all_beta_gamma_parameters:
            p.requires_grad_(True)

        optimizer = torch.optim.Adam(all_beta_gamma_parameters + all_scale_parameters)

        for epoch in range(5):
            quant_out = model(input_tensor)
            loss = torch.nn.functional.mse_loss(orig_out, quant_out)
            loss.backward()
            optimizer.step()

            if epoch < 4:
                optimizer.zero_grad()

        # All scale and beta, gamma params should have a grad
        for p in all_scale_parameters + all_beta_gamma_parameters:
            assert p.grad is not None

        new_out = model(input_tensor)
        assert not torch.equal(new_out, orig_out)

    @pytest.mark.parallel
    def test_qlinear_layer_replacement(self):
        model = ModelWithConsecutiveLinearBlocks().eval()
        model_copy = copy.deepcopy(model)
        input_shape = (1, 3, 32, 64)
        torch.random.manual_seed(1)
        dummy_input = torch.rand(input_shape)
        out_1 = model(copy.deepcopy(dummy_input))

        add_qlinear_layers(model, _make_quantizer_map(model))
        out_2 = model(copy.deepcopy(dummy_input))

        # verify weights have not changed and the classes are swapped correctly
        for linear_block_1, linear_block_2 in zip(model.blocks, model_copy.blocks):
            assert torch.equal(
                linear_block_1.layer1.weight, linear_block_2.layer1.weight
            )
            assert torch.equal(
                linear_block_1.layer2.weight, linear_block_2.layer2.weight
            )

            assert isinstance(linear_block_1.layer1, QuantizedLinear)
            assert isinstance(linear_block_1.layer2, QuantizedLinear)

        # multiple calls show no change in model parameters (no attrs set to train mode)
        out_2_a = model(copy.deepcopy(dummy_input))
        assert torch.equal(out_2, out_2_a)

        for linear_block in model.blocks:
            linear_block.layer1.param_quantizers["weight"] = None
            linear_block.layer2.param_quantizers["weight"] = None

        # with params removed, we should get the un-quantized output
        out_3 = model(copy.deepcopy(dummy_input))
        assert torch.equal(out_3, out_1)

    @pytest.mark.parallel
    def test_existing_encoding_range_is_preserved(self):
        model = torch.nn.Sequential(torch.nn.Linear(4, 3))
        encoding_min = [-1.0, -2.0, -3.0]
        encoding_max = [0.875, 1.75, 2.625]
        bitwidth = 4

        encodings = [
            libpymo.TfEncoding(
                min_value,
                max_value,
                *calculate_delta_offset(
                    min_value,
                    max_value,
                    bitwidth,
                    use_symmetric_encodings=True,
                    use_strict_symmetric=False,
                ),
                bitwidth,
            )
            for min_value, max_value in zip(encoding_min, encoding_max)
        ]

        quantizer = Mock(
            bitwidth=bitwidth,
            get_encodings=Mock(return_value=encodings),
            is_encoding_frozen=Mock(return_value=False),
        )
        add_qlinear_layers(model, per_module_quantizers={"0": quantizer})
        adascale_qdq = model[0].param_quantizers["weight"]
        expected_min = torch.tensor(encoding_min).reshape(adascale_qdq.shape)
        expected_max = torch.tensor(encoding_max).reshape(adascale_qdq.shape)
        assert isinstance(adascale_qdq, AdaScaleLinearWeightQdq)
        assert torch.equal(adascale_qdq.min, expected_min)
        assert torch.equal(adascale_qdq.max, expected_max)

    @pytest.mark.parallel
    def test_frozen_quantizer_is_not_replaced_with_adascale_quantizer(self):
        model = torch.nn.Sequential(
            torch.nn.Linear(4, 4),
            torch.nn.Linear(4, 4),
        )

        quantizers = _make_quantizer_map(model)
        quantizers["0"].is_encoding_frozen.return_value = True
        add_qlinear_layers(model, per_module_quantizers=quantizers)

        frozen_qdq = model[0].param_quantizers["weight"]
        assert isinstance(frozen_qdq, WeightQdq)
        assert all(not param.requires_grad for param in frozen_qdq.parameters())
        assert isinstance(model[1].param_quantizers["weight"], AdaScaleLinearWeightQdq)

        beta_gamma, scales = get_adascale_trainable_params(model)
        assert len(beta_gamma) == 2
        assert len(scales) == 2

    @pytest.mark.parallel
    @pytest.mark.parametrize(
        "make_layer, qmodule_cls",
        [
            (lambda: torch.nn.Linear(4, 4), QuantizedLinear),
            (lambda: torch.nn.Conv2d(4, 4, 1), QuantizedConv2d),
        ],
    )
    def test_disabled_quantizer_layer_is_left_unwrapped(self, make_layer, qmodule_cls):
        model = torch.nn.Sequential(make_layer(), make_layer())
        disabled_layer = model[0]
        disabled_weight = disabled_layer.weight.detach().clone()

        quantizers = _make_quantizer_map(model)
        quantizers["0"].enabled = False
        quantizers["1"].enabled = True
        add_qlinear_layers(model, per_module_quantizers=quantizers)

        # Disabled layer stays the original fp module, so the block matches the sim
        assert model[0] is disabled_layer
        assert not isinstance(model[0], qmodule_cls)
        assert torch.equal(model[0].weight, disabled_weight)
        assert isinstance(model[1], qmodule_cls)

        # Only the enabled layer contributes AdaScale params
        beta_gamma, scales = get_adascale_trainable_params(model)
        trainable = {id(p) for p in beta_gamma + scales}
        enabled_params = {
            id(p) for p in model[1].param_quantizers["weight"].parameters()
        }
        assert trainable
        assert trainable <= enabled_params

    @pytest.mark.parallel
    def test_single_quantizer_backprop(self):
        """
        Given:
        - Create QDQ module, store initial scale and create adascale equivalent with the QDQ module
        - Set Adascale params requires_grad to True
        When:
        - Train with random data
        - Save S2, S3
        Then:
        - S2, S3 Should not be zeros
        - Compare original scale with new scale
        """

        weight_shape, qdq_shape = (30, 20), (30, 1)
        torch.manual_seed(0)
        weight_tensor = torch.rand(*weight_shape)

        torch.manual_seed(1)
        expected_tensor = torch.rand(*weight_shape)

        qdq = WeightQdq(weight_tensor, qdq_shape, 4)

        adascale_qdq = AdaScaleLinearWeightQdq(weight_tensor, qdq_shape, 4)
        assert torch.equal(adascale_qdq.min, qdq.min)
        assert torch.equal(adascale_qdq.max, qdq.max)
        assert torch.equal(qdq(weight_tensor), adascale_qdq(weight_tensor))

        beta_gamma, scale_params = adascale_qdq.get_adascale_trainable_parameters()
        for p in beta_gamma + scale_params:
            assert p.requires_grad

        orig_output = adascale_qdq(weight_tensor)
        prev_loss = None
        optimizer = torch.optim.Adam(beta_gamma + scale_params)
        for epoch in range(5):
            quant_out = adascale_qdq(weight_tensor)
            loss = torch.nn.functional.mse_loss(expected_tensor, quant_out)
            assert prev_loss != loss
            prev_loss = loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

        adascale_out = adascale_qdq(weight_tensor)
        # verify training is changing the output
        assert not torch.equal(adascale_out, orig_output)

        # verify adascale_qdq can be converted to regular qdq
        weight_after_adascale_fold = adascale_qdq.get_folded_weight(weight_tensor)

        new_qdq = WeightQdq(weight_after_adascale_fold, qdq_shape, 4)
        new_qdq.set_range(adascale_qdq.get_min(), adascale_qdq.get_max())

        assert torch.allclose(adascale_qdq.get_max(), new_qdq.get_max())
        assert torch.allclose(adascale_qdq.get_min(), new_qdq.get_min())

        modified_out = new_qdq(weight_after_adascale_fold)
        assert torch.allclose(modified_out, adascale_out)

    @staticmethod
    def _expert_block(num_experts=4, dtype=torch.float32):
        """A block of same-shaped experts, each run only if routed, plus a differently shaped
        layer that has nothing to group with."""

        class Experts(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.experts = torch.nn.ModuleList(
                    torch.nn.Linear(16, 8, bias=False) for _ in range(num_experts)
                )
                self.out = torch.nn.Linear(8, 4, bias=False)

            def forward(self, x, routed):
                y = torch.zeros(x.shape[0], 8, dtype=x.dtype, device=x.device)
                for expert, run in zip(self.experts, routed):
                    if run:
                        y = y + expert(x)
                return self.out(y)

        torch.manual_seed(0)
        block = Experts().to(dtype)
        return add_qlinear_layers(block, _make_quantizer_map(block))

    def _train(self, block, batched, routings, dtype=torch.float32):
        """Train the block's AdaScale params for a few steps; return outputs and grads."""
        helper = _BatchedWeightQdq(block) if batched else None
        bg, sc = get_adascale_trainable_params(block)
        params = bg + sc
        for p in params:
            p.requires_grad_(True)
        optimizer = torch.optim.Adam(params, lr=1e-2)
        torch.manual_seed(1)
        xs = [torch.randn(5, 16, dtype=dtype) for _ in routings]
        outputs, grads = [], []
        for x, routed in zip(xs, routings):
            out = block(x, routed)
            out.float().pow(2).sum().backward()
            outputs.append(out.detach().clone())
            grads.append(
                [None if p.grad is None else p.grad.detach().clone() for p in params]
            )
            optimizer.step()
            optimizer.zero_grad()
        if helper is not None:
            helper.remove()
        return outputs, grads, [p.detach().clone() for p in params]

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_batched_weight_qdq_matches_per_layer(self, dtype):
        """
        Given: A block of four same-shaped experts behind data-dependent branches, plus one
               other layer
        When: Its AdaScale params are trained with the weight QDQ batched, and without
        Then: The outputs, the gradients (None for experts a step didn't run) and the trained
              params are bit-identical, and only the experts are batched
        """
        routings = [
            (True, True, True, True),
            (True, False, True, False),
            (False, False, False, True),
        ]
        reference = self._train(self._expert_block(dtype=dtype), False, routings, dtype)
        block = self._expert_block(dtype=dtype)
        helper = _BatchedWeightQdq(block)
        assert helper.num_batched == 4
        helper.remove()
        batched = self._train(block, True, routings, dtype)

        for ref, got in zip(reference[0], batched[0]):
            assert torch.equal(ref, got)
        for ref_step, got_step in zip(reference[1], batched[1]):
            for ref, got in zip(ref_step, got_step):
                assert (ref is None) == (got is None)
                if ref is not None:
                    assert torch.equal(ref, got)
        for ref, got in zip(reference[2], batched[2]):
            assert torch.equal(ref, got)

    def test_batched_weight_qdq_skips_frozen_and_unique_layers(self):
        """
        Given: A block with experts whose quantizers are frozen (plain WeightQdq)
        When: The weight QDQ is batched
        Then: Nothing is batched, and removing it leaves the block computing as before
        """
        block = self._expert_block()
        for expert in block.experts:
            qdq = expert.param_quantizers["weight"]
            expert.param_quantizers["weight"] = WeightQdq(
                expert.weight, qdq.shape, qdq.bitwidth
            )
        helper = _BatchedWeightQdq(block)
        assert helper.num_batched == 0
        x = torch.randn(3, 16)
        expected = block(x, (True,) * 4)
        helper.remove()
        assert torch.equal(block(x, (True,) * 4), expected)

    def test_batched_weight_qdq_is_not_reused_across_forwards(self):
        """
        Given: A batched block whose expert 0 did not run in a forward
        When: Its weights change and it runs in the next forward
        Then: It uses the new weights, not the QDQ'd weight handed to it for the earlier forward
        """
        block = self._expert_block()
        helper = _BatchedWeightQdq(block)
        x = torch.randn(3, 16)
        block(x, (False, True, True, True))
        with torch.no_grad():
            block.experts[0].weight.mul_(2.0)
        got = block(x, (True, False, False, False))
        helper.remove()
        assert torch.equal(got, block(x, (True, False, False, False)))

    def test_batched_weight_qdq_skips_blockwise_layers(self):
        """
        Given: A block whose experts have block-wise AdaScale quantizers
        When: The weight QDQ is batched
        Then: Nothing is batched
        """
        block = self._expert_block()
        for expert in block.experts:
            expert.param_quantizers["weight"].block_size = [1, 8]
        assert _BatchedWeightQdq(block).num_batched == 0

    @staticmethod
    def _grads(
        block, batched, routings, accumulate, dtype=torch.float32, compiled=False
    ):
        """Gradients of the block's AdaScale params after the forwards in ``routings``,
        summed into one backward, or one backward each, accumulated."""
        helper = _BatchedWeightQdq(block, compiled=compiled) if batched else None
        bg, sc = get_adascale_trainable_params(block)
        params = bg + sc
        for p in params:
            p.requires_grad_(True)
        torch.manual_seed(1)
        device = next(block.parameters()).device
        xs = [torch.randn(5, 16, dtype=dtype).to(device) for _ in routings]
        losses = [
            block(x, routed).float().pow(2).sum() for x, routed in zip(xs, routings)
        ]
        if accumulate:
            # one backward per forward, but each forward must stay alive until its backward
            for loss in losses:
                loss.backward()
        else:
            sum(losses).backward()
        if helper is not None:
            helper.remove()
        return [None if p.grad is None else p.grad.clone() for p in params]

    @pytest.mark.parametrize("accumulate", [False, True])
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_batched_weight_qdq_grads_with_several_forwards(self, accumulate, dtype):
        """
        Given: Two forwards that run different experts (0-1, then 1-2; expert 3 in neither)
        When: Their losses are backpropagated together, or one backward each with the
              gradients accumulated, with the weight QDQ batched and without
        Then: The gradients are bit-identical: an expert that only the first forward ran keeps
              its gradient, and the one neither ran gets none
        """
        routings = [(True, True, False, False), (False, True, True, False)]
        reference = self._grads(
            self._expert_block(dtype=dtype), False, routings, accumulate, dtype
        )
        batched = self._grads(
            self._expert_block(dtype=dtype), True, routings, accumulate, dtype
        )
        assert sum(g is None for g in reference) == 4  # expert 3's s2, s3, beta, gamma
        for ref, got in zip(reference, batched):
            assert (ref is None) == (got is None)
            if ref is not None:
                assert torch.equal(ref, got)

    @pytest.mark.cuda
    @pytest.mark.parametrize("accumulate", [False, True])
    def test_compiled_batched_weight_qdq_gives_unused_experts_no_grad(self, accumulate):
        """
        Given: Two forwards on CUDA that run different experts (0-1, then 1-2; expert 3 in
               neither), with the batched weight QDQ compiled
        When: They are backpropagated together, or one backward each
        Then: Exactly the experts that ran get gradients, as without batching
        """
        if not torch.cuda.is_available():
            pytest.skip("needs CUDA")
        from aimet_onnx.adascale import quantizer as qz

        qz._reset_compiled_stacked_qdq()
        routings = [(True, True, False, False), (False, True, True, False)]
        reference = self._grads(
            self._expert_block().cuda(), False, routings, accumulate
        )
        compiled = self._grads(
            self._expert_block().cuda(), True, routings, accumulate, compiled=True
        )
        assert [g is None for g in compiled] == [g is None for g in reference]

    def test_batched_weight_qdq_stores_weights_once(self):
        """
        Given: A block of four same-shaped experts
        When: Its weight QDQ is batched, and batching is removed
        Then: The experts' weights become views of one stacked tensor with their values
              unchanged, and stay so after removal (copy-back reads them from there)
        """
        block = self._expert_block()
        before = [expert.weight.detach().clone() for expert in block.experts]
        helper = _BatchedWeightQdq(block)
        (stacked,) = helper._weights
        for i, (expert, weight) in enumerate(zip(block.experts, before)):
            assert expert.weight.data_ptr() == stacked[i].data_ptr()
            assert torch.equal(expert.weight, weight)
        helper.remove()
        assert block.experts[0].weight.data_ptr() == stacked[0].data_ptr()
        # Batching the block again keeps the weights where they are
        again = _BatchedWeightQdq(block)
        assert again._weights[0] is stacked
        # but not while another batching of it is active
        with pytest.raises(RuntimeError, match="already batched"):
            _BatchedWeightQdq(block)
        again.remove()

    def test_batched_weight_qdq_rejects_a_moved_block(self):
        """
        Given: A batched block whose experts' weights were replaced (as moving it to another
               device does)
        When: It runs
        Then: It raises rather than quantizing the stale stacked weights
        """
        block = self._expert_block()
        _BatchedWeightQdq(block)
        expert = block.experts[0]
        expert.weight = torch.nn.Parameter(expert.weight.detach().clone())
        with pytest.raises(RuntimeError, match="no longer views"):
            block(torch.randn(3, 16), (True,) * 4)

    @pytest.mark.cuda
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_compiled_batched_weight_qdq_is_close(self, dtype):
        """
        Given: A block of same-shaped experts on CUDA with trained-looking AdaScale params
        When: Its weight QDQ is batched, eager and compiled
        Then: The QDQ'd weights differ by at most one quantization step, on a small fraction of
              elements, and so do the gradients of the AdaScale params
        """
        if not torch.cuda.is_available():
            pytest.skip("needs CUDA")
        from aimet_onnx.adascale import quantizer as qz

        qz._reset_compiled_stacked_qdq()
        block = self._expert_block(num_experts=8, dtype=dtype).cuda()
        params = sum(get_adascale_trainable_params(block), [])
        torch.manual_seed(2)
        with torch.no_grad():
            for p in params:
                p.add_(torch.randn_like(p) * 0.02)
        layers = list(block.experts)
        step = max(
            float(l.param_quantizers["weight"].get_scale().max()) for l in layers
        )
        weights = torch.stack([layer.weight.detach() for layer in layers])
        used = set(range(len(layers)))
        results = []
        for compiled in (False, True):
            for p in params:
                p.requires_grad_(True)
                p.grad = None
            out = _BatchedWeightQdq._qdq(layers, weights, used, compiled)
            out.float().square().sum().backward()
            results.append(
                (
                    out.detach().float(),
                    [p.grad.detach().clone() for p in params if p.grad is not None],
                )
            )
        (eager, eager_grads), (comp, comp_grads) = results
        diff = (eager - comp).abs()
        assert float(diff.max()) <= step * 1.01
        assert int((diff > 0).sum()) <= max(1, eager.numel() // 1000)
        for a, b in zip(eager_grads, comp_grads):
            torch.testing.assert_close(b, a, rtol=0.1, atol=1e-6 * float(a.abs().max()))

    @pytest.mark.cuda
    def test_quantize_dequantize_compiles_into_one_graph(self):
        """
        Given: The stacked AdaScale weight QDQ of a group of experts on CUDA
        When: Dynamo traces it with fullgraph
        Then: It is one graph with no breaks: WeightQdq.quantize_dequantize's argument and
              dtype checks don't split it
        """
        if not torch.cuda.is_available():
            pytest.skip("needs CUDA")
        from aimet_onnx.adascale import quantizer as qz

        block = self._expert_block(num_experts=4).cuda()
        layers = list(block.experts)
        qdqs = [layer.param_quantizers["weight"] for layer in layers]
        args = [torch.stack([layer.weight.detach() for layer in layers])]
        for attr in ("s2", "s3", "gamma", "beta", "min", "max"):
            args.append(torch.stack([getattr(qdq, attr).detach() for qdq in qdqs]))
        args += [qdqs[0].qmin, qdqs[0].qmax, 0.0]
        torch._dynamo.reset()
        explanation = torch._dynamo.explain(qz._stacked_qdq)(*args)
        assert explanation.graph_count == 1
        assert explanation.graph_break_count == 0

    @pytest.mark.cuda
    def test_compiled_weight_qdq_keeps_compiling_past_the_recompile_limit(self):
        """
        Given: More distinct expert-weight shapes than dynamo's default recompile limit (8)
        When: The batched QDQ runs compiled on each
        Then: Every shape is compiled, rather than falling back to eager after the 8th
        """
        if not torch.cuda.is_available():
            pytest.skip("needs CUDA")
        from aimet_onnx.adascale import quantizer as qz

        qz._reset_compiled_stacked_qdq()
        torch._dynamo.reset()
        try:
            with patch.object(qz._logger, "warning") as warning:
                for out_features in range(2, 14):
                    layers = [
                        QuantizedLinear(torch.nn.Linear(16, out_features, bias=False))
                        for _ in range(2)
                    ]
                    for layer in layers:
                        layer.cuda()
                    weights = torch.stack([layer.weight.detach() for layer in layers])
                    _BatchedWeightQdq._qdq(layers, weights, {0, 1}, compiled=True)
            warning.assert_not_called()
        finally:
            qz._reset_compiled_stacked_qdq()

    def test_each_adascale_run_compiles_afresh(self):
        """
        Given: The compiled weight QDQ already built by an earlier AdaScale run
        When: AdaScale runs again with compiling on
        Then: It starts from a fresh compiled function, so the earlier model's weight shapes
              don't count towards the recompile limit
        """
        from aimet_onnx.adascale import adascale_optimizer as opt
        from aimet_onnx.adascale import quantizer as qz

        qz._COMPILED_STACKED_QDQ = earlier = object()
        try:
            with (
                patch.object(opt, "_COMPILE_WEIGHT_QDQ", True),
                patch.object(
                    AdaScale,
                    "_disable_activation_quantizers",
                    side_effect=RuntimeError("stop"),
                ),
                pytest.raises(RuntimeError, match="stop"),
            ):
                AdaScale._apply_adascale(Mock(), [{}], [])
            assert qz._COMPILED_STACKED_QDQ is not earlier
        finally:
            qz._reset_compiled_stacked_qdq()

    def test_compiled_weight_qdq_falls_back_to_eager(self):
        """
        Given: torch.compile fails when the compiled weight QDQ is first called
        When: The batched QDQ runs with compiling on
        Then: It warns once and gives exactly the eager result, now and on later calls
        """
        from aimet_onnx.adascale import quantizer as qz

        qz._reset_compiled_stacked_qdq()
        block = self._expert_block()
        layers = list(block.experts)
        weights = torch.stack([layer.weight.detach() for layer in layers])
        used = set(range(len(layers)))
        expected = _BatchedWeightQdq._qdq(layers, weights, used).detach()

        def broken(*_args, **_kwargs):
            raise RuntimeError("no triton")

        try:
            with patch("torch.compile", return_value=broken):
                first = _BatchedWeightQdq._qdq(
                    layers, weights, used, compiled=True
                ).detach()
            second = _BatchedWeightQdq._qdq(
                layers, weights, used, compiled=True
            ).detach()
        finally:
            qz._reset_compiled_stacked_qdq()
        assert torch.equal(first, expected)
        assert torch.equal(second, expected)

    @pytest.mark.parallel
    def test_get_adascale_trainable_params_linear(self):
        model = ModelWithConsecutiveLinearBlocks().eval()
        add_qlinear_layers(model, _make_quantizer_map(model))
        all_beta_gamma_parameters, all_scale_parameters = get_adascale_trainable_params(
            model
        )
        assert (
            len(all_beta_gamma_parameters) == 8
        )  # 2 blocks * 2 linear layers * 2 params(beta, gamma)
        assert (
            len(all_scale_parameters) == 8
        )  # 2 blocks * 2 linear layers * 2 params(s2, s3)

    @pytest.mark.parallel
    def test_get_adascale_trainable_params_conv(self):
        model = ModelWithConsecutiveConvBlocks().eval()
        add_qlinear_layers(model, _make_quantizer_map(model))
        all_beta_gamma_parameters, all_scale_parameters = get_adascale_trainable_params(
            model
        )
        assert (
            len(all_beta_gamma_parameters) == 8
        )  # 2 blocks * 2 conv layers * 2 params(beta, gamma)
        assert (
            len(all_scale_parameters) == 12
        )  # 2 blocks * 2 conv layers * 3 params(s2, s3, s4)

    @pytest.mark.parallel
    def test_adascale_forward_linear(self):
        weight_shape, qdq_shape = (3, 10), (3, 1)
        out_channels_dim = 0
        torch.manual_seed(0)
        bw = 4

        weight_tensor = torch.rand(*weight_shape)

        # torch.rand returns random values in [0, 1)
        # here is the math for finding min, max, scale, offset for symmetric quantization
        expected_max = torch.max(
            weight_tensor.view(weight_shape[0], -1), dim=1
        ).values.reshape(qdq_shape)
        expected_scale = expected_max / float(
            2 ** (bw - 1) - 1
        )  # 2^(bits-1)-1 = 7 for 4 bits
        expected_min = -1 * expected_max - expected_scale

        adascale_qdq = AdaScaleLinearWeightQdq(weight_tensor, qdq_shape, 4)

        # At construction, min, max, scale, offset should match expected values, since the learnable scales are 0
        assert torch.allclose(adascale_qdq.get_max(), expected_max)
        assert torch.allclose(adascale_qdq.get_min(), expected_min)
        assert torch.allclose(adascale_qdq.get_scale(), expected_scale)
        assert torch.equal(adascale_qdq.get_offset(), torch.zeros(qdq_shape))

        def simple_ada_qdq(weight, max, min, s2, s3, gamma, beta):
            # simple adascale forward that mimics the one in AdaScaleLinearWeightQdq
            scaled_weight = (weight / torch.exp(s2)) / torch.exp(s3)
            max = max * torch.exp(gamma)  # new max
            min = min * torch.exp(beta)  # new min
            scale = (max - min) / float(2 ** (bw) - 1)  # new scale

            # Regular qdq
            quantized = torch.clamp(
                torch.round(scaled_weight / scale), -(2 ** (bw - 1)), 2 ** (bw - 1) - 1
            )
            dequantized = quantized * scale

            return dequantized

        # With s2, s3 = 0, beta, gamma = 0, output should match simple_ada_qdq output
        test_s2 = torch.full(weight_shape, 0.0)
        test_s3 = torch.full(qdq_shape, 0.0)
        test_gamma = torch.full(qdq_shape, 0.0)
        test_beta = torch.full(qdq_shape, 0.0)

        out_1 = adascale_qdq(weight_tensor)
        out_2 = simple_ada_qdq(
            weight_tensor,
            expected_max,
            expected_min,
            test_s2,
            test_s3,
            test_gamma,
            test_beta,
        )
        assert torch.allclose(out_1, out_2)

        # With s2 = 1, s3 = 0, beta, gamma = 0, output should match simple_ada_qdq output
        test_s2 = torch.full(weight_shape, 1.0)
        test_s3 = torch.full(qdq_shape, 0.0)
        test_gamma = torch.full(qdq_shape, 0.0)
        test_beta = torch.full(qdq_shape, 0.0)

        adascale_qdq.s2.data = test_s2

        out_1 = adascale_qdq(weight_tensor)
        out_2 = simple_ada_qdq(
            weight_tensor,
            expected_max,
            expected_min,
            test_s2,
            test_s3,
            test_gamma,
            test_beta,
        )
        assert torch.allclose(out_1, out_2)

        # With s2 = 1, s3 = 1, beta, gamma = 1, output should match simple_ada_qdq output
        test_s2 = torch.full(weight_shape, 1.0)
        test_s3 = torch.full(qdq_shape, 1.0)
        test_gamma = torch.full(qdq_shape, 1.0)
        test_beta = torch.full(qdq_shape, 1.0)

        adascale_qdq.s2.data = test_s2
        adascale_qdq.s3.data = test_s3
        adascale_qdq.gamma.data = test_gamma
        adascale_qdq.beta.data = test_beta

        out_1 = adascale_qdq(weight_tensor)
        out_2 = simple_ada_qdq(
            weight_tensor,
            expected_max,
            expected_min,
            test_s2,
            test_s3,
            test_gamma,
            test_beta,
        )
        assert torch.allclose(out_1, out_2)

    @pytest.mark.parallel
    def test_adascale_forward_conv(self):
        weight_shape, qdq_shape = (3, 10, 5, 5), (3, 1, 1, 1)
        s4_shape = (1, 10, 1, 1)
        out_channels_dim = 0
        torch.manual_seed(0)
        bw = 4

        weight_tensor = torch.rand(*weight_shape)

        # torch.rand returns random values in [0, 1)
        # here is the math for finding min, max, scale, offset for symmetric quantization
        expected_max = torch.max(
            weight_tensor.view(weight_shape[0], -1), dim=1
        ).values.reshape(qdq_shape)
        expected_scale = expected_max / float(
            2 ** (bw - 1) - 1
        )  # 2^(bits-1)-1 = 7 for 4 bits
        expected_min = -1 * expected_max - expected_scale

        adascale_qdq = AdaScaleConvWeightQdq(weight_tensor, qdq_shape, 4)

        # At construction, min, max, scale, offset should match expected values, since the learnable scales are 0
        assert torch.allclose(adascale_qdq.get_max(), expected_max)
        assert torch.allclose(adascale_qdq.get_min(), expected_min)
        assert torch.allclose(adascale_qdq.get_scale(), expected_scale)
        assert torch.equal(adascale_qdq.get_offset(), torch.zeros(qdq_shape))

        def simple_ada_qdq(weight, max, min, s2, s3, s4, gamma, beta):
            # simple adascale forward that mimics the one in AdaScaleLinearWeightQdq
            scaled_weight = ((weight / torch.exp(s2)) / torch.exp(s3)) / torch.exp(s4)
            max = max * torch.exp(gamma)  # new max
            min = min * torch.exp(beta)  # new min
            scale = (max - min) / float(2 ** (bw) - 1)  # new scale

            # Regular qdq
            quantized = torch.clamp(
                torch.round(scaled_weight / scale), -(2 ** (bw - 1)), 2 ** (bw - 1) - 1
            )
            dequantized = quantized * scale

            return dequantized

        # With s2, s3 = 0, beta, gamma = 0, output should match simple_ada_qdq output
        test_s2 = torch.full(weight_shape, 0.0)
        test_s3 = torch.full(qdq_shape, 0.0)
        test_s4 = torch.full(s4_shape, 0.0)
        test_gamma = torch.full(qdq_shape, 0.0)
        test_beta = torch.full(qdq_shape, 0.0)

        out_1 = adascale_qdq(weight_tensor)
        out_2 = simple_ada_qdq(
            weight_tensor,
            expected_max,
            expected_min,
            test_s2,
            test_s3,
            test_s4,
            test_gamma,
            test_beta,
        )
        assert torch.allclose(out_1, out_2)

        # With s2 = 1, s3 = 0, beta, gamma = 0, output should match simple_ada_qdq output
        test_s2 = torch.full(weight_shape, 1.0)
        test_s3 = torch.full(qdq_shape, 0.0)
        test_s4 = torch.full(s4_shape, 0.0)
        test_gamma = torch.full(qdq_shape, 0.0)
        test_beta = torch.full(qdq_shape, 0.0)

        adascale_qdq.s2.data = test_s2

        out_1 = adascale_qdq(weight_tensor)
        out_2 = simple_ada_qdq(
            weight_tensor,
            expected_max,
            expected_min,
            test_s2,
            test_s3,
            test_s4,
            test_gamma,
            test_beta,
        )
        assert torch.allclose(out_1, out_2)

        # With s2 = 1, s3 = 1, beta, gamma = 1, output should match simple_ada_qdq output
        test_s2 = torch.full(weight_shape, 1.0)
        test_s3 = torch.full(qdq_shape, 1.0)
        test_s4 = torch.full(s4_shape, 1.0)
        test_gamma = torch.full(qdq_shape, 1.0)
        test_beta = torch.full(qdq_shape, 1.0)

        adascale_qdq.s2.data = test_s2
        adascale_qdq.s3.data = test_s3
        adascale_qdq.s4.data = test_s4
        adascale_qdq.gamma.data = test_gamma
        adascale_qdq.beta.data = test_beta

        out_1 = adascale_qdq(weight_tensor)
        out_2 = simple_ada_qdq(
            weight_tensor,
            expected_max,
            expected_min,
            test_s2,
            test_s3,
            test_s4,
            test_gamma,
            test_beta,
        )
        assert torch.allclose(out_1, out_2)

    @pytest.mark.parallel
    def test_block_level_api(self):
        model = ModelWithConsecutiveLinearBlocks().eval()
        input_shape = (1, 3, 32, 64)
        torch.random.manual_seed(1)
        dummy_input = [torch.rand(input_shape), torch.rand(input_shape)]
        weight_names = [
            "onnx::MatMul_24",
            "onnx::MatMul_25",
            "onnx::MatMul_26",
            "onnx::MatMul_27",
        ]
        with tempfile.TemporaryDirectory() as tempdir:
            torch.onnx.export(
                model,
                dummy_input[0],
                tempdir + "/model.onnx",
                input_names=["input"],
                output_names=["output"],
                dynamo=False,
            )
            model_onnx = load_model(tempdir + "/model.onnx")
            sim = QuantizationSimModel(
                model_onnx,
                [dummy_input],
                config_file="htp_v73",
            )
            sim._compute_param_encodings(overwrite=False)
            qt_input = []
            for t in dummy_input:
                qt_input.append(
                    t * 0.3
                )  # making quantized input different from fp input

            original_weights = {}
            for initializer in sim.model.model.graph.initializer:
                if initializer.name in weight_names:
                    weight_array = numpy_helper.to_array(initializer)
                    original_weights[initializer.name] = weight_array.copy()

            orig_enc = {}
            for quantizer_name in weight_names:
                orig_enc[quantizer_name] = sim.qc_quantize_op_dict[
                    quantizer_name
                ].get_encodings()

            for i in range(len(model.blocks)):
                block_input_output_names = [
                    (["input"], ["/blocks.0/layer2/Add_output_0"]),
                    (["/blocks.0/layer2/Add_output_0"], ["output"]),
                ]
                sim_model: onnx_ir.Model = onnx_ir.from_proto(sim.model.model)
                onnx_ir.passes.common.TopologicalSortPass().call(sim_model)
                AdaScale.optimize_adascale_block(
                    sim_model,
                    sim.qc_quantize_op_dict,
                    dummy_input,
                    qt_input,
                    block_input_output_names=block_input_output_names[i],
                    beta_gamma_lr=1e-3,
                    scales_lr=5e-4,
                    num_iterations=100,
                )
                sim._reset_model(sim_model)  # pylint: disable=protected-access

            updated_weights = {}
            for initializer in sim.model.model.graph.initializer:
                if initializer.name in weight_names:
                    weight_array = numpy_helper.to_array(initializer)
                    updated_weights[initializer.name] = weight_array.copy()

            for weight in weight_names:
                assert not np.all(original_weights[weight] == updated_weights[weight])

            for quantizer_name in weight_names:
                updated_enc = sim.qc_quantize_op_dict[quantizer_name].get_encodings()
                consolidated_delta_updated_enc = [
                    updated_enc[i].delta for i in range(len(updated_enc))
                ]
                consolidated_delta_orig_enc = [
                    orig_enc[quantizer_name][i].delta
                    for i in range(len(orig_enc[quantizer_name]))
                ]
                assert consolidated_delta_updated_enc != consolidated_delta_orig_enc

    @pytest.mark.parallel
    def test_block_level_api_respects_per_quantizer_bitwidth(self):
        """optimize_adascale_block must honor each weight quantizer's own bitwidth
        (e.g. an int8 override on an otherwise int4 sim) rather than forcing every
        Linear in the block to a single hardcoded bitwidth."""
        model = ModelWithConsecutiveLinearBlocks().eval()
        input_shape = (1, 3, 32, 64)
        torch.random.manual_seed(1)
        dummy_input = [torch.rand(input_shape), torch.rand(input_shape)]
        qt_input = [t * 0.3 for t in dummy_input]
        boosted_weight_name = "onnx::MatMul_24"

        with tempfile.TemporaryDirectory() as tempdir:
            torch.onnx.export(
                model,
                dummy_input[0],
                tempdir + "/model.onnx",
                input_names=["input"],
                output_names=["output"],
                dynamo=False,
            )
            model_onnx = load_model(tempdir + "/model.onnx")
            sim = QuantizationSimModel(
                model_onnx,
                [dummy_input],
                config_file="htp_v73",
                default_param_bw=4,
            )
            sim.qc_quantize_op_dict[boosted_weight_name].set_bitwidth(8)
            sim._compute_param_encodings(overwrite=False)

            block_input_output_names = (["input"], ["/blocks.0/layer2/Add_output_0"])
            sim_model = onnx_ir.from_proto(sim.model.model)
            onnx_ir.passes.common.TopologicalSortPass().call(sim_model)
            AdaScale.optimize_adascale_block(
                sim_model,
                sim.qc_quantize_op_dict,
                dummy_input,
                qt_input,
                block_input_output_names=block_input_output_names,
                beta_gamma_lr=1e-3,
                scales_lr=5e-4,
                num_iterations=5,
            )
            sim.model.model.CopyFrom(onnx_ir.to_proto(sim_model))

            boosted_enc = sim.qc_quantize_op_dict[boosted_weight_name].get_encodings()
            other_enc = sim.qc_quantize_op_dict["onnx::MatMul_25"].get_encodings()

            assert all(e.bw == 8 for e in boosted_enc)
            assert all(e.bw == 4 for e in other_enc)
            # int8 symmetric offset is -128, not the int4 default of -8
            assert all(e.offset == -128 for e in boosted_enc)

    @staticmethod
    def _adascale_experts(model, routes, flag=True, num_iterations=20):
        """
        AdaScale on the whole experts block; returns the sim and weights/encodings before and
        after. routes is (route0, route1) for both samples, or one such pair per sample.
        """
        rng = np.random.default_rng(0)
        xs = [rng.standard_normal((4, 4)).astype(np.float32) for _ in range(2)]
        if not isinstance(routes[0], tuple):
            routes = [routes] * len(xs)
        feeds = [
            {"x": x, "route0": np.array([r0]), "route1": np.array([r1])}
            for x, (r0, r1) in zip(xs, routes)
        ]
        input_names = ["x", "route0", "route1"]
        if len(model.graph.input) == 1:
            feeds, input_names = [{"x": x} for x in xs], ["x"]
        with _quantize_subgraphs_enabled(flag):
            sim = QuantizationSimModel(
                model,
                [feeds[0]],
                default_param_bw=4,
                providers=["CPUExecutionProvider"],
            )
        sim._compute_param_encodings(dummy_input=feeds[0])

        def snapshot():
            weights = {
                name: numpy_helper.to_array(init).copy()
                for name, init in (
                    (i.name, i) for i in sim.model.model.graph.initializer
                )
                if name in ("w0", "w1")
            }
            encodings = {
                name: [e.delta for e in sim.qc_quantize_op_dict[name].get_encodings()]
                for name in ("w0", "w1")
                if name in sim.qc_quantize_op_dict
            }
            return weights, encodings

        before = snapshot()
        sim_model = onnx_ir.from_proto(sim.model.model)
        onnx_ir.passes.common.TopologicalSortPass().call(sim_model)
        torch.manual_seed(0)
        fp_inputs = [[feed[name] for name in input_names] for feed in feeds]
        AdaScale.optimize_adascale_block(
            sim_model,
            sim.qc_quantize_op_dict,
            fp_inputs,
            [
                [arr * 0.9 if arr.dtype == np.float32 else arr for arr in inp]
                for inp in fp_inputs
            ],
            block_input_output_names=(input_names, ["y1"]),
            num_iterations=num_iterations,
        )
        sim._reset_model(sim_model)  # pylint: disable=protected-access
        return sim, before, snapshot()

    def test_block_level_api_if_matches_flat(self):
        """
        Given: An MoE block with an If per expert, every expert routed
        When: AdaScale optimizes the block
        Then: Expert weights and encodings change, exactly as for the same block written without If.
              The If must be transparent to AdaScale.
        """
        _, if_before, if_after = self._adascale_experts(
            models_for_tests.predicated_experts_model(), (True, True)
        )
        _, _, flat_after = self._adascale_experts(
            models_for_tests.flat_experts_model(), (True, True)
        )
        for name in ("w0", "w1"):
            assert not np.array_equal(if_before[0][name], if_after[0][name])
            assert if_before[1][name] != if_after[1][name]
            np.testing.assert_array_equal(if_after[0][name], flat_after[0][name])
            assert if_after[1][name] == flat_after[1][name]

    @pytest.mark.parametrize("routes", [(True, False), (False, False)])
    def test_block_with_unrouted_expert_raises(self, routes):
        """
        Given: An MoE block where no sample is routed to expert 1, or to any expert
        When: AdaScale optimizes the block
        Then: It raises naming expert 1's weight, as calibrating such a sim raises too
        """
        with pytest.raises(RuntimeError, match=r"If branches of \[.*'w1'\]"):
            self._adascale_experts(models_for_tests.predicated_experts_model(), routes)

    def test_apply_adascale_with_unrouted_expert_raises_upfront(self):
        """
        Given: An MoE model where no sample is routed to expert 1
        When: AdaScale is applied
        Then: It raises naming expert 1's If branch and weight, before optimizing any block
        """
        model = models_for_tests.predicated_experts_model()
        rng = np.random.default_rng(0)
        inputs = [
            {
                "x": rng.standard_normal((4, 4)).astype(np.float32),
                "route0": np.array([True]),
                "route1": np.array([False]),
            }
            for _ in range(2)
        ]
        with _quantize_subgraphs_enabled():
            sim = QuantizationSimModel(
                model, default_param_bw=4, providers=["CPUExecutionProvider"]
            )
        sim._compute_param_encodings(dummy_input=inputs[0])

        with patch.object(AdaScale, "optimize_adascale_block") as optimize_mock:
            with pytest.raises(
                RuntimeError, match="then_branch of If node if_1.*weight w1"
            ):
                AdaScale._apply_adascale(sim, inputs, [("x", "y1")], num_iterations=1)
        optimize_mock.assert_not_called()

    @staticmethod
    def _nested_if_model():
        """
        outer -> y      then_branch: inner -> t_o   then_branch: x, w_in -> in_mm -> i_o
                                                    else_branch: x -> e_id -> ie_o
                        else_branch: x -> o_id -> oe_o
        """
        dim = models_for_tests.DIM
        w_in = numpy_helper.from_array(
            np.random.default_rng(0).standard_normal((dim, dim)).astype(np.float32),
            "w_in",
        )
        ti = models_for_tests._ti

        def branch(nodes, name, output):
            return onnx.helper.make_graph(nodes, name, [], [ti(output, [dim, dim])])

        inner = onnx.helper.make_node(
            "If",
            ["route_in"],
            ["t_o"],
            name="inner",
            then_branch=branch(
                [onnx.helper.make_node("MatMul", ["x", "w_in"], ["i_o"], name="in_mm")],
                "then_in",
                "i_o",
            ),
            else_branch=branch(
                [onnx.helper.make_node("Identity", ["x"], ["ie_o"], name="e_id")],
                "else_in",
                "ie_o",
            ),
        )
        outer = onnx.helper.make_node(
            "If",
            ["route_out"],
            ["y"],
            name="outer",
            then_branch=branch([inner], "then_out", "t_o"),
            else_branch=branch(
                [onnx.helper.make_node("Identity", ["x"], ["oe_o"], name="o_id")],
                "else_out",
                "oe_o",
            ),
        )
        return models_for_tests._control_flow_model(
            onnx.helper.make_graph(
                [outer],
                "outer_graph",
                [
                    ti("x", [dim, dim]),
                    ti("route_out", [1], onnx.TensorProto.BOOL),
                    ti("route_in", [1], onnx.TensorProto.BOOL),
                ],
                [ti("y", [dim, dim])],
                [w_in],
            )
        )

    @pytest.mark.parametrize(
        "routes, raises",
        [
            # Every sample takes the outer then_branch, but never the inner one
            ([(True, False), (True, False)], True),
            # Each If's then_branch is taken, but never by the same sample
            ([(True, False), (False, True)], True),
            ([(True, False), (True, True)], False),
        ],
    )
    def test_apply_adascale_checks_nested_ifs_upfront(self, routes, raises):
        """
        Given: A weight in the then_branch of an If nested in the then_branch of another
        When: AdaScale is applied
        Then: It raises before optimizing, naming both branches, unless a sample takes both
        """
        model = self._nested_if_model()
        rng = np.random.default_rng(0)
        inputs = [
            {
                "x": rng.standard_normal((4, 4)).astype(np.float32),
                "route_out": np.array([outer]),
                "route_in": np.array([inner]),
            }
            for outer, inner in routes
        ]
        with _quantize_subgraphs_enabled():
            sim = QuantizationSimModel(
                model, default_param_bw=4, providers=["CPUExecutionProvider"]
            )
        sim._compute_param_encodings(dummy_input=inputs[0])

        with patch.object(AdaScale, "optimize_adascale_block") as optimize_mock:
            if not raises:
                AdaScale._apply_adascale(sim, inputs, [("x", "y")], num_iterations=1)
                optimize_mock.assert_called_once()
                return
            with pytest.raises(
                RuntimeError,
                match="then_branch of If node outer, then_branch of If node inner.*w_in",
            ):
                AdaScale._apply_adascale(sim, inputs, [("x", "y")], num_iterations=1)
        optimize_mock.assert_not_called()

    def test_block_routing_checked_after_one_pass(self):
        """
        Given: An MoE block where no sample is routed to expert 1
        When: AdaScale optimizes the block for many iterations
        Then: It raises once every sample has run, not after all iterations, and copies back
              nothing
        """
        from aimet_onnx.adascale import adascale_optimizer as opt

        real_loss_fn = opt._mse_loss_fn
        calls = []

        def loss_fn(fp_out, qt_out, data_idx=None):
            calls.append(data_idx)
            return real_loss_fn(fp_out, qt_out)

        with (
            patch("aimet_onnx.adascale.adascale_optimizer._mse_loss_fn", loss_fn),
            patch(
                "aimet_onnx.adascale.adascale_optimizer.copy_pt_weights_to_onnx"
            ) as copy,
            pytest.raises(RuntimeError, match=r"If branches of \['w1'\]"),
        ):
            self._adascale_experts(
                models_for_tests.predicated_experts_model(),
                (True, False),
                num_iterations=50,
            )
        # Two samples: the check runs after the second iteration
        assert len(calls) == 2
        copy.assert_not_called()

    def test_block_expert_routed_by_a_sample_the_loop_skips(self):
        """
        Given: An MoE block where only the second sample is routed to expert 1
        When: AdaScale stops after the first sample, e.g. with early stopping
        Then: It doesn't raise; expert 1 is left as is, like any layer the loop didn't reach
        """
        _, before, after = self._adascale_experts(
            models_for_tests.predicated_experts_model(),
            [(True, False), (True, True)],
            num_iterations=1,
        )
        np.testing.assert_array_equal(before[0]["w1"], after[0]["w1"])

    def test_block_with_unrouted_disabled_expert(self):
        """
        Given: An MoE block where no sample is routed to expert 1, whose weight quantizer is
               disabled (e.g. a LoRA weight during base-model AdaScale)
        When: AdaScale optimizes the block
        Then: It doesn't raise, as AdaScale doesn't optimize expert 1, upfront or per block
        """
        rng = np.random.default_rng(0)
        inputs = [
            {
                "x": rng.standard_normal((4, 4)).astype(np.float32),
                "route0": np.array([True]),
                "route1": np.array([False]),
            }
            for _ in range(2)
        ]
        with _quantize_subgraphs_enabled():
            sim = QuantizationSimModel(
                models_for_tests.predicated_experts_model(),
                default_param_bw=4,
                providers=["CPUExecutionProvider"],
            )
        sim._compute_param_encodings(dummy_input=inputs[0])
        sim.qc_quantize_op_dict["w1"].enabled = False
        AdaScale._apply_adascale(sim, inputs, [("x", "y1")], num_iterations=1)

    def test_apply_adascale_hands_back_a_replaced_model(self):
        """
        Given: An MoE sim whose experts AdaScale optimizes
        When: AdaScale finishes
        Then: The sim holds a new ModelProto (replaced, not copied into, so the old one is freed)
              carrying the trained weights, its quantizer and graph lookups point into the new
              one, and the rebuilt session runs
        """
        rng = np.random.default_rng(0)
        inputs = [
            {
                "x": rng.standard_normal((4, 4)).astype(np.float32),
                "route0": np.array([True]),
                "route1": np.array([True]),
            }
            for _ in range(2)
        ]
        with _quantize_subgraphs_enabled():
            sim = QuantizationSimModel(
                models_for_tests.predicated_experts_model(),
                default_param_bw=4,
                providers=["CPUExecutionProvider"],
            )
        sim._compute_param_encodings(dummy_input=inputs[0])
        old_proto = sim.model.model

        def w1(proto):
            for graph in _iterate_graphs_recursive(proto.graph):
                for init in graph.initializer:
                    if init.name == "w1":
                        return numpy_helper.to_array(init)
            raise AssertionError("w1 not found")

        before = w1(old_proto).copy()
        AdaScale._apply_adascale(sim, inputs, [("x", "y1")], num_iterations=5)

        assert sim.model.model is not old_proto
        assert not np.array_equal(w1(sim.model.model), before)
        sim.session.run(None, inputs[0])

    def test_connected_graph_follows_adascale_weights(self):
        """
        Given: A sim
        When: AdaScale writes its optimized weights back into the sim
        Then: The connected graph's parameters read the sim's weights, not detached copies
        """
        rng = np.random.default_rng(0)
        inputs = [
            {
                "x": rng.standard_normal((4, 4)).astype(np.float32),
                "route0": np.array([route0]),
                "route1": np.array([route1]),
            }
            for route0, route1 in [(True, True), (True, False)]
        ]
        with _quantize_subgraphs_enabled():
            sim = QuantizationSimModel(
                models_for_tests.predicated_experts_model(),
                default_param_bw=4,
                providers=["CPUExecutionProvider"],
            )
        sim._compute_param_encodings(dummy_input=inputs[0])
        AdaScale._apply_adascale(sim, inputs, [("x", "y1")], num_iterations=1)

        value_map = onnx_ir.convenience.create_value_mapping(sim.ir_model.graph)
        params = [
            product
            for op in sim.connected_graph.get_all_ops().values()
            for product, _ in op.parameters.values()
            if product.name in value_map
        ]
        assert params
        for product in params:
            # ConnectedGraph._reset_model() rebinds each Value's const_value to the sim's
            # tensor by name (meta/connectedgraph.py:_rebind_static_tensors) rather than
            # replacing the Value wrapper itself, so identity holds on const_value, not Value.
            assert product.value.const_value is value_map[product.name].const_value

    def test_block_weight_read_by_both_branches_raises(self):
        """
        Given: An If whose branches both read the same weight
        When: AdaScale optimizes the block
        Then: It raises naming the weight and both layers, as each branch would optimize its
              own copy and only one could be copied back
        """
        model = models_for_tests.predicated_experts_model()
        if_1 = next(node for node in model.graph.node if node.name == "if_1")
        else_1 = next(attr.g for attr in if_1.attribute if attr.name == "else_branch")
        del else_1.node[:]
        else_1.node.extend(
            [
                onnx.helper.make_node("MatMul", ["x", "w1"], ["e1_m"], name="e1_mm"),
                onnx.helper.make_node("Add", ["e1_m", "y0"], ["e1_o"], name="e1_add"),
            ]
        )
        with pytest.raises(
            RuntimeError,
            match=r"read by more than one layer: \{'w1': \['if_1.then_branch.t1_mm', "
            r"'if_1.else_branch.e1_mm'\]\}",
        ):
            self._adascale_experts(model, [(True, True), (True, False)])

    def test_apply_adascale_raise_leaves_sim_usable(self):
        """
        Given: An MoE model where no sample is routed to expert 1
        When: AdaScale raises for it
        Then: The sim still runs, with the original weights
        """
        model = models_for_tests.predicated_experts_model()
        rng = np.random.default_rng(0)
        inputs = [
            {
                "x": rng.standard_normal((4, 4)).astype(np.float32),
                "route0": np.array([True]),
                "route1": np.array([False]),
            }
            for _ in range(2)
        ]
        with _quantize_subgraphs_enabled():
            sim = QuantizationSimModel(
                model, default_param_bw=4, providers=["CPUExecutionProvider"]
            )
        sim._compute_param_encodings(dummy_input=inputs[0])
        before = {
            i.name: numpy_helper.to_array(i) for i in sim.model.model.graph.initializer
        }
        with pytest.raises(RuntimeError, match="weight w1"):
            AdaScale._apply_adascale(sim, inputs, [("x", "y1")], num_iterations=1)

        sim.session.run(None, inputs[0])
        for init in sim.model.model.graph.initializer:
            np.testing.assert_array_equal(
                numpy_helper.to_array(init), before[init.name]
            )

    def test_apply_adascale_checks_only_ifs_in_optimized_blocks(self):
        """
        Given: An MoE model where no sample is routed to expert 1
        When: AdaScale is applied to a block holding only expert 0
        Then: It optimizes the block, as expert 1 isn't in it
        """
        model = models_for_tests.predicated_experts_model()
        rng = np.random.default_rng(0)
        inputs = [
            {
                "x": rng.standard_normal((4, 4)).astype(np.float32),
                "route0": np.array([True]),
                "route1": np.array([False]),
            }
            for _ in range(2)
        ]
        with _quantize_subgraphs_enabled():
            sim = QuantizationSimModel(
                model, default_param_bw=4, providers=["CPUExecutionProvider"]
            )
        sim._compute_param_encodings(dummy_input=inputs[0])

        with patch.object(AdaScale, "optimize_adascale_block") as optimize_mock:
            AdaScale._apply_adascale(sim, inputs, [("x", "y0")], num_iterations=1)
        optimize_mock.assert_called_once()

    def test_branch_weights_without_quantizers_raise(self):
        """
        Given: A sim built without subgraph quantization, so expert weights have no quantizer
        When: AdaScale optimizes the block
        Then: It raises, naming the layers, instead of skipping the experts silently
        """
        with pytest.raises(RuntimeError, match="if_0.then_branch.t0_mm"):
            self._adascale_experts(
                models_for_tests.predicated_experts_model(), (True, True), flag=False
            )

    def test_branch_declared_weight(self):
        """
        Given: An If whose else branch declares its own weight
        When: AdaScale optimizes the block, on samples taking either branch
        Then: The branch weight changes in the branch where it is declared
        """
        model = models_for_tests.weighted_if_model()
        # Off the clamp bounds, unlike -eye, so its scales get gradients
        the_if = next(n for n in model.graph.node if n.op_type == "If")
        else_branch = next(a.g for a in the_if.attribute if a.name == "else_branch")
        else_branch.initializer[0].CopyFrom(
            numpy_helper.from_array(
                np.random.default_rng(1).standard_normal((4, 4)).astype(np.float32),
                "w_else",
            )
        )
        rng = np.random.default_rng(0)
        feeds = [
            {"x": rng.standard_normal((4, 4)).astype(np.float32), "cond": np.array([c])}
            for c in (True, False)
        ]
        with _quantize_subgraphs_enabled():
            sim = QuantizationSimModel(
                model,
                [feeds[0]],
                default_param_bw=4,
                providers=["CPUExecutionProvider"],
            )
        sim.compute_encodings(feeds)

        def w_else():
            the_if = next(n for n in sim.model.model.graph.node if n.op_type == "If")
            else_branch = next(
                attr.g for attr in the_if.attribute if attr.name == "else_branch"
            )
            return numpy_helper.to_array(
                next(i for i in else_branch.initializer if i.name == "w_else")
            ).copy()

        before = w_else()
        sim_model = onnx_ir.from_proto(sim.model.model)
        onnx_ir.passes.common.TopologicalSortPass().call(sim_model)
        fp_inputs = [[feed["x"], feed["cond"]] for feed in feeds]
        AdaScale.optimize_adascale_block(
            sim_model,
            sim.qc_quantize_op_dict,
            fp_inputs,
            [[x * 0.9, cond] for x, cond in fp_inputs],
            block_input_output_names=(["x", "cond"], ["y"]),
            num_iterations=20,
        )
        sim._reset_model(sim_model)  # pylint: disable=protected-access
        assert not np.array_equal(before, w_else())

    @pytest.mark.parallel
    def test_apply_adascale_does_not_optimize_frozen_quantizer(self):
        torch.manual_seed(1)
        np.random.seed(1)
        model = _export_decoder_with_ids(LlamaStyleDecoder())
        topology = analyze_llm_topology(model, STRUCTURAL_MODEL_TYPE)
        node_by_name = {node.name: node for node in model.graph.node}
        frozen_weight_name = node_by_name[topology.blocks[0].q_proj[0]].input[1]
        unfrozen_weight_name = node_by_name[topology.blocks[0].k_proj[0]].input[1]

        sim = QuantizationSimModel(
            model,
            param_type="int4",
            activation_type="int16",
        )
        inputs = {}
        for graph_input in sim.session.get_inputs():
            shape = [dim if isinstance(dim, int) else 1 for dim in graph_input.shape]
            if "int" in graph_input.type:
                inputs[graph_input.name] = np.random.randint(0, _VOCAB, shape).astype(
                    np.int64
                )
            else:
                inputs[graph_input.name] = np.zeros(shape, dtype=np.float32)

        sim._compute_param_encodings(overwrite=False)
        sim.qc_quantize_op_dict[frozen_weight_name].freeze_encodings()
        original_weights = {
            initializer.name: numpy_helper.to_array(initializer).copy()
            for initializer in sim.model.model.graph.initializer
            if initializer.name in (frozen_weight_name, unfrozen_weight_name)
        }
        original_frozen_encodings = [
            (encoding.min, encoding.max, encoding.delta, encoding.offset)
            for encoding in sim.qc_quantize_op_dict[frozen_weight_name].get_encodings()
        ]

        AdaScale.apply_adascale(
            sim,
            [inputs],
            adascale_model_config_dict["llama"],
            num_iterations=5,
            topology=topology,
        )

        updated_weights = {
            initializer.name: numpy_helper.to_array(initializer).copy()
            for initializer in sim.model.model.graph.initializer
            if initializer.name in (frozen_weight_name, unfrozen_weight_name)
        }
        updated_frozen_encodings = [
            (encoding.min, encoding.max, encoding.delta, encoding.offset)
            for encoding in sim.qc_quantize_op_dict[frozen_weight_name].get_encodings()
        ]

        assert np.array_equal(
            updated_weights[frozen_weight_name],
            original_weights[frozen_weight_name],
        )
        assert updated_frozen_encodings == original_frozen_encodings
        assert not np.array_equal(
            updated_weights[unfrozen_weight_name],
            original_weights[unfrozen_weight_name],
        )

    @pytest.mark.parallel
    @pytest.mark.parametrize("seq_len", [8, 32, 2048])
    def test_mse_loss_fn(self, seq_len):
        """lp_loss equals MSE scaled by the sequence length S (dim 1)."""
        from aimet_onnx.adascale import adascale_optimizer as opt

        torch.manual_seed(0)
        fp_out = torch.rand(4, seq_len, 16)  # [B, S, H]
        qt_out = torch.rand(4, seq_len, 16)

        lp = opt._mse_loss_fn(fp_out, qt_out)

        mse = torch.nn.functional.mse_loss(fp_out, qt_out)
        assert torch.allclose(lp, mse * seq_len)

    @pytest.mark.parallel
    def test_block_level_adascale_early_stopping(self):
        """Integration test for the _EARLY_STOPPING flag using the real factory and
        _EarlyStopping."""
        from aimet_onnx.adascale import adascale_optimizer as opt
        from aimet_onnx.common.early_stopping import _EarlyStoppingConfig

        model = ModelWithConsecutiveLinearBlocks().eval()
        input_shape = (1, 3, 32, 64)
        torch.random.manual_seed(1)
        dummy_input = [torch.rand(input_shape), torch.rand(input_shape)]
        qt_input = [t * 0.3 for t in dummy_input]

        num_iterations = 20
        block_input_output_names = (["input"], ["/blocks.0/layer2/Add_output_0"])

        real_loss_fn = opt._mse_loss_fn

        def make_counting_loss_fn(counter):
            def loss_fn(fp_out, qt_out, data_idx):
                counter[0] += 1
                return real_loss_fn(fp_out, qt_out)

            return loss_fn

        def run_block(counter):
            with tempfile.TemporaryDirectory() as tempdir:
                torch.onnx.export(
                    model,
                    dummy_input[0],
                    tempdir + "/model.onnx",
                    input_names=["input"],
                    output_names=["output"],
                    dynamo=False,
                )
                model_onnx = load_model(tempdir + "/model.onnx")
                sim = QuantizationSimModel(
                    model_onnx,
                    [dummy_input],
                    config_file="htp_v73",
                )
                sim._compute_param_encodings(overwrite=False)

                sim_model = onnx_ir.from_proto(sim.model.model)
                onnx_ir.passes.common.TopologicalSortPass().call(sim_model)
                AdaScale.optimize_adascale_block(
                    sim_model,
                    sim.qc_quantize_op_dict,
                    dummy_input,
                    qt_input,
                    block_input_output_names=block_input_output_names,
                    beta_gamma_lr=1e-3,
                    scales_lr=5e-4,
                    num_iterations=num_iterations,
                    loss_fn=make_counting_loss_fn(counter),
                )

        # Early stopping ON.
        cfg = _EarlyStoppingConfig(check_interval=1, rel_threshold=1e9, window=1)
        on_count = [0]
        with patch.object(opt, "_EARLY_STOPPING", cfg):
            run_block(on_count)
        assert 0 < on_count[0] < num_iterations

        # Early stopping OFF: the loop should run the full num_iterations = 20 iterations.
        assert opt._EARLY_STOPPING is None
        off_count = [0]
        run_block(off_count)
        assert off_count[0] == num_iterations

    @pytest.mark.cuda
    def test_adascale_gpu_memory_leak(self):
        """
        Test that GPU memory doesn't leak during AdaScale optimization loop.
        """
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")

        class ModelWithTwoInputs(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear1 = torch.nn.Linear(1024, 512)
                self.linear2 = torch.nn.Linear(512, 256)

            def forward(self, x1, x2):
                combined = x1 + x2
                out = self.linear1(combined)
                out = torch.nn.functional.relu(out)
                return self.linear2(out)

        model = ModelWithTwoInputs().eval()
        input_shape = (2, 512, 1024)
        torch.random.manual_seed(1)

        # Each sample is a LIST of tensors (multiple inputs)
        fp_inputs = [
            [torch.rand(input_shape), torch.rand(input_shape)],
            [torch.rand(input_shape), torch.rand(input_shape)],
        ]

        with tempfile.TemporaryDirectory() as tempdir:
            torch.onnx.export(
                model,
                (fp_inputs[0][0], fp_inputs[0][1]),
                tempdir + "/model.onnx",
                input_names=["input1", "input2"],
                output_names=["output"],
                dynamo=False,
            )
            onnx_model = load_model(tempdir + "/model.onnx")
            sim = QuantizationSimModel(
                onnx_model,
                fp_inputs[0],
            )
            sim._compute_param_encodings(overwrite=False)

            quantized_inputs = []
            for inputs in fp_inputs:
                quantized_inputs.append([inp * 0.3 for inp in inputs])

            # Clear memory before test
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

            # Monitor memory during optimization by monkey-patching
            memory_samples = []
            original_adam_step = torch.optim.Adam.step
            iteration_counter = [0]

            def step_with_memory_tracking(self, *args, **kwargs):
                result = original_adam_step(self, *args, **kwargs)
                iteration_counter[0] += 1
                if iteration_counter[0] in [1, 5, 10, 15]:
                    torch.cuda.synchronize()
                    memory_samples.append(
                        {
                            "iteration": iteration_counter[0],
                            "memory_mb": torch.cuda.memory_allocated() / 1e6,
                        }
                    )
                return result

            torch.optim.Adam.step = step_with_memory_tracking
            try:
                block_input_output_names = (["input1", "input2"], ["output"])
                sim_model = onnx_ir.from_proto(sim.model.model)
                onnx_ir.passes.common.TopologicalSortPass().call(sim_model)
                AdaScale.optimize_adascale_block(
                    sim_model,
                    sim.qc_quantize_op_dict,
                    fp_inputs,
                    quantized_inputs,
                    block_input_output_names=block_input_output_names,
                    beta_gamma_lr=1e-3,
                    scales_lr=5e-4,
                    num_iterations=15,
                    device=torch.device("cuda:0"),
                )
                sim.model.model.CopyFrom(onnx_ir.to_proto(sim_model))
            finally:
                torch.optim.Adam.step = original_adam_step

            assert len(memory_samples) == 4

            # Check that memory is stable across all iterations stamps
            mem_at_iter_1 = memory_samples[0]["memory_mb"]
            mem_at_iter_5 = memory_samples[1]["memory_mb"]
            mem_at_iter_10 = memory_samples[2]["memory_mb"]
            mem_at_iter_15 = memory_samples[3]["memory_mb"]

            # Check each iteration against baseline
            max_allowed_diff_pct = 0.05

            for idx, (iteration, memory) in enumerate(
                [(5, mem_at_iter_5), (10, mem_at_iter_10), (15, mem_at_iter_15)]
            ):
                if idx == 0:
                    continue
                diff_pct = abs(memory - mem_at_iter_1) / mem_at_iter_1
                assert diff_pct < max_allowed_diff_pct


def test_get_pt_block_reads_bfloat16_weights():
    """
    Given: A bfloat16 ONNX model
    When: Convert it to a PyTorch block
    Then: The block holds the model's bfloat16 weight values, not their raw bits
    """
    model = models_for_tests.simple_mlp_model(torch.bfloat16)
    ir_model = onnx_ir.from_proto(model)
    pt_block, param_map = get_pt_block(ir_model, (["input"], ["output"]))

    weights = dict(pt_block.named_parameters())
    for pt_name, onnx_name in param_map.items():
        expected = ir_model.graph.initializers[onnx_name].const_value.numpy()
        weight = weights[f"{pt_name}.weight"]
        assert weight.dtype == torch.bfloat16
        # Gemm(transB=1) stores the weight in nn.Linear's (out, in) layout
        assert np.array_equal(
            weight.detach().float().numpy(), expected.astype(np.float32)
        )


def test_get_pt_block_maps_unnamed_if_branch_weights():
    """
    Given: Two unnamed Ifs, each with an unnamed MatMul in its then_branch
    When: Convert the model to a PyTorch block
    Then: Each layer maps to its own weight, under the name onnx2torch gives it (If, If_1)
    """
    model = models_for_tests.predicated_experts_model()
    for node in model.graph.node:
        node.name = ""
        for attr in node.attribute:
            for branch_node in attr.g.node:
                branch_node.name = ""
    ir_model = onnx_ir.from_proto(model)
    pt_block, param_map = get_pt_block(ir_model, (["x", "route0", "route1"], ["y1"]))

    assert param_map == {"If.then_branch.MatMul": "w0", "If_1.then_branch.MatMul": "w1"}
    modules = dict(pt_block.named_modules())
    for pt_name, onnx_name in param_map.items():
        expected = ir_model.graph.initializers[onnx_name].const_value.numpy()
        np.testing.assert_array_equal(
            modules[pt_name].weight.detach().numpy(), expected.T
        )


def test_weight_qdq_keeps_fp32_range_for_bfloat16_weight():
    """
    Given: A bfloat16 weight
    When: Create an AdaScale weight quantizer for it
    Then: The quantizer's min/max are kept in float32, so loading an encoding from
          the sim does not round it to bfloat16
    """
    weight = torch.randn(8, 16).to(torch.bfloat16)
    qdq = AdaScaleLinearWeightQdq(weight, (8, 1), bitwidth=4)
    assert qdq.min.dtype == qdq.max.dtype == torch.float32

    max_val = torch.full((8, 1), 0.2113)
    qdq.set_range(-max_val, max_val)
    assert torch.equal(qdq.max, max_val)
    assert qdq(weight).dtype == torch.bfloat16


@pytest.mark.cuda
@pytest.mark.parametrize("io_dtype", [torch.float32, torch.bfloat16])
def test_adascale_with_bfloat16_model(io_dtype):
    """
    Given: Model computing in bfloat16, with float32 or bfloat16 graph inputs/outputs
    When: Apply AdaScale
    Then: Every weight is updated and stays bfloat16, its encoding is frozen, and the
          encodings stay close to those of the equivalent float32 model
    """
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        pytest.skip("CUDA EP not available")

    rng = np.random.default_rng(0)
    fp32_inputs = [
        {"input": rng.standard_normal((64, 16)).astype(np.float32)} for _ in range(4)
    ]
    weight_names = ("fc1.weight", "fc2.weight")

    def run_adascale(model, inputs):
        sim = QuantizationSimModel(
            model,
            param_type="int4",
            activation_type="int16",
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        sim._compute_param_encodings(overwrite=False)
        # The block spans both Gemms, from the first Gemm's input to the last's output
        gemms = [node for node in model.graph.node if node.op_type == "Gemm"]
        block_end_points = [(gemms[0].input[0], gemms[-1].output[0])]
        original_weights = {
            init.name: numpy_helper.to_array(init).copy()
            for init in sim.model.model.graph.initializer
        }
        AdaScale._apply_adascale(sim, inputs, block_end_points, num_iterations=50)
        return sim, original_weights

    # Round the float32 model's weights to bfloat16 so both models start equal
    fp32_model = models_for_tests.simple_mlp_model(torch.float32)
    for init in fp32_model.graph.initializer:
        rounded = numpy_helper.to_array(init).astype(ml_dtypes.bfloat16)
        init.CopyFrom(numpy_helper.from_array(rounded.astype(np.float32), init.name))
    bf16_inputs = (
        fp32_inputs
        if io_dtype == torch.float32
        else [
            {"input": item["input"].astype(ml_dtypes.bfloat16)} for item in fp32_inputs
        ]
    )
    fp32_sim, _ = run_adascale(fp32_model, fp32_inputs)
    bf16_sim, original_weights = run_adascale(
        models_for_tests.simple_mlp_model(torch.bfloat16, io_dtype=io_dtype),
        bf16_inputs,
    )

    initializers = {init.name: init for init in bf16_sim.model.model.graph.initializer}
    for name in weight_names:
        assert initializers[name].data_type == onnx.TensorProto.BFLOAT16
        assert not np.array_equal(
            numpy_helper.to_array(initializers[name]), original_weights[name]
        ), name
        bf16_quantizer = bf16_sim.qc_quantize_op_dict[name]
        assert bf16_quantizer.is_encoding_frozen(), name
        fp32_max = np.array(
            [e.max for e in fp32_sim.qc_quantize_op_dict[name].get_encodings()]
        )
        bf16_max = np.array([e.max for e in bf16_quantizer.get_encodings()])
        assert np.allclose(fp32_max, bf16_max, atol=0.03 * np.abs(fp32_max).max()), name

    """
    When: Calibrate activations after AdaScale
    Then: The sim runs end-to-end on bfloat16 inputs
    """
    bf16_sim.compute_encodings(bf16_inputs)


@pytest.mark.parallel
class TestRequiredBlockInputs:
    """Unit tests for ``required_block_inputs`` — the intermediate tensors and
    graph inputs required to extract a block subgraph.

    The companion residual-name resolution (``resolve_residual_tensor_name``) is
    owned by ``llm_topology`` and tested in ``test_llm_topology.py``.
    """

    @staticmethod
    def _graph(text: str) -> onnx_ir.Graph:
        return onnx_ir.from_onnx_text(text).graph

    def test_required_extras_collects_unbounded_graph_input(self):
        """When the subgraph reachable from ``output_names`` depends on a graph
        input not listed in ``input_names``, that input is returned as an extra."""
        graph = self._graph(
            """
            <ir_version: 8, opset_import: ["": 18]>
            g (float[N, 4] residual, float[N, 4] side) => (float[N, 4] out) {
                out = Add(residual, side)
            }
            """
        )
        extras = required_block_inputs(graph, ["residual"], ["out"])
        assert set(extras) == {"residual", "side"}

    def test_required_extras_empty_when_fully_declared(self):
        """When every producer chain terminates at an already-declared input,
        no extras are needed."""
        graph = self._graph(
            """
            <ir_version: 8, opset_import: ["": 18]>
            g (float[N, 4] residual) => (float[N, 4] out) {
                out = Relu(residual)
            }
            """
        )
        assert required_block_inputs(graph, ["residual"], ["out"]) == ["residual"]

    def test_required_extras_ignores_initializers(self):
        """Initializers (constants baked into the graph) are not counted as
        unbounded inputs — only true graph inputs are."""
        graph = self._graph(
            """
            <ir_version: 8, opset_import: ["": 18]>
            g (float[N, 4] residual) => (float[N, 4] out)
            <float[4] bias = {0.0, 0.0, 0.0, 0.0}>
            {
                out = Add(residual, bias)
            }
            """
        )
        assert required_block_inputs(graph, ["residual"], ["out"]) == ["residual"]

    def test_required_extras_follow_if_branch_reads(self):
        """If branches read tensors of the enclosing graph by name, not as node inputs; those
        tensors are required too."""
        graph = onnx_ir.from_proto(models_for_tests.predicated_experts_model()).graph
        assert set(required_block_inputs(graph, [], ["y1"])) == {
            "x",
            "route0",
            "route1",
        }

    def test_gemma4_shared_kv_samples_multiple_residuals(self):
        """
        A shared-KV block is cut at both its own and its KV source residual.

        Block 3 reuses K/V projected from block 1's input.
        subgraph should retain only that K/V path and block 3
        """
        onnx_model = _export_gemma4_shared_kv_decoder(Gemma4StyleDecoder())
        nodes = {node.name: node for node in onnx_model.graph.node}
        block_end_points = [
            (
                nodes[f"/block{index}/input_norm/Pow"].input[0],
                nodes[f"/block{index}/Add_6"].output[0],
            )
            for index in range(4)
        ]

        ir_model = onnx_ir.from_proto(onnx_model)
        block_starts = [start for start, _ in block_end_points]
        # Last block end
        block_end = block_end_points[-1][1]
        block_inputs = required_block_inputs(ir_model.graph, block_starts, [block_end])
        assert set(block_inputs) == {
            "past_value_1_in",  # Block 3 gets KV cache from block 1
            "past_key_1_in",
            block_end_points[1][0],  # Required to recompute block 1 KV
            block_end_points[3][0],
            "per_layer_inputs",  # Required for all blocks
        }

        subgraph = onnx_ir.convenience.extract(
            ir_model.graph, block_inputs, [block_end]
        )
        node_names = {node.name for node in subgraph.all_nodes()}
        # Nothing from block0 or block2 should be included in subgraph
        assert not any("/block0/" in name for name in node_names)
        assert not any("/block2/" in name for name in node_names)
        # Only KV layers from block1 may be run again
        assert "/block1/q_proj/MatMul" not in node_names
        assert "/block1/o_proj/MatMul" not in node_names
        assert "/block1/down_proj/MatMul" not in node_names
        # Subgraph should include block3 layers
        assert "/block3/q_proj/MatMul" in node_names
        assert "/block3/o_proj/MatMul" in node_names
        assert "/block3/up_proj/MatMul" in node_names
        assert "/block3/gate_proj/MatMul" in node_names
        assert "/block3/down_proj/MatMul" in node_names
        assert "/block3/per_layer_projection/MatMul" in node_names


@pytest.mark.parallel
class TestTopologyArgument:
    """``apply_adascale`` takes its block structure from an ``LlmTopology``.

    Discovering that structure belongs to ``llm_topology``; AdaScale only consumes
    it. These tests pin the handoff: the explicit-topology path, the fallback that
    still discovers internally (and warns), and the errors raised when a topology
    cannot describe the model being optimized.

    Every test analyzes the **float** model before the sim is built, which is the
    recommended workflow: topology describes the model, so it is derived once from
    the float graph and then used for whatever sim is built from it.
    """

    @staticmethod
    def _float_model():
        torch.manual_seed(0)
        return _export_decoder_with_ids(LlamaStyleDecoder())

    @staticmethod
    def _sim(model):
        return aimet_onnx.QuantizationSimModel(
            model, param_type="int4", activation_type="int16"
        )

    @staticmethod
    def _inputs(sim):
        """One calibration sample, keyed and ordered exactly like the graph inputs."""
        feed = {}
        for graph_input in sim.session.get_inputs():
            shape = [dim if isinstance(dim, int) else 1 for dim in graph_input.shape]
            if "int" in graph_input.type:
                feed[graph_input.name] = np.random.randint(0, _VOCAB, shape).astype(
                    np.int64
                )
            else:
                feed[graph_input.name] = np.zeros(shape, dtype=np.float32)
        return [feed]

    def test_float_model_topology_matches_internal_discovery(self):
        """A float-model topology and the sim's own discovery must agree exactly.

        Two guarantees in one: passing a topology cannot change which blocks get
        optimized, so the argument is safe to adopt; and a topology analyzed on the
        float graph — before any quantizer exists — still names tensors the sim graph
        has, which is what makes the recommended analyze-then-quantize workflow valid.
        """
        model = self._float_model()
        # float model, before the sim
        topology = analyze_llm_topology(model, STRUCTURAL_MODEL_TYPE)
        sim = self._sim(model)
        inputs = self._inputs(sim)
        config = adascale_model_config_dict["llama"]

        with patch.object(AdaScale, "_apply_adascale") as apply_mock:
            with pytest.warns(UserWarning, match="may become required"):
                AdaScale.apply_adascale(sim, inputs, config, num_iterations=1)
            discovered = apply_mock.call_args[0][2]

            AdaScale.apply_adascale(
                sim, inputs, config, num_iterations=1, topology=topology
            )
            from_topology = apply_mock.call_args[0][2]

        assert len(from_topology) == 2  # the fixture decoder has two blocks
        assert from_topology == discovered

    def test_explicit_topology_does_not_warn(self):
        """Passing a topology is the supported call; it must stay warning-free."""
        model = self._float_model()
        topology = analyze_llm_topology(model, STRUCTURAL_MODEL_TYPE)
        sim = self._sim(model)
        inputs = self._inputs(sim)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with patch.object(AdaScale, "_apply_adascale"):
                AdaScale.apply_adascale(
                    sim,
                    inputs,
                    adascale_model_config_dict["llama"],
                    num_iterations=1,
                    topology=topology,
                )

        assert not [
            warning
            for warning in caught
            if "may become required" in str(warning.message)
        ]

    def test_topology_without_blocks_raises(self):
        """An empty topology means AdaScale has nothing to optimize — say so."""
        sim = self._sim(self._float_model())
        with pytest.raises(ValueError, match="no decoder blocks"):
            AdaScale.apply_adascale(
                sim,
                self._inputs(sim),
                adascale_model_config_dict["llama"],
                num_iterations=1,
                topology=LlmTopology(),
            )

    def test_block_without_residual_names_raises(self):
        """A block with no residual boundary cannot be sliced out of the graph."""
        model = self._float_model()
        topology = analyze_llm_topology(model, STRUCTURAL_MODEL_TYPE)
        sim = self._sim(model)
        topology.blocks[1].residual_output = None

        with pytest.raises(ValueError, match="residual-stream boundary"):
            AdaScale.apply_adascale(
                sim,
                self._inputs(sim),
                adascale_model_config_dict["llama"],
                num_iterations=1,
                topology=topology,
            )

    def test_boundaries_absent_from_model_raise_before_optimization(self):
        """A topology built from a different model fails up front.

        Left unchecked, the mismatch surfaces much later as an opaque onnxruntime
        error while sampling block activations, so assert both that it raises and
        that no block optimization was attempted.
        """
        sim = self._sim(self._float_model())
        stale_boundaries = [("no_such_residual_in", "no_such_residual_out")]

        with patch.object(AdaScale, "optimize_adascale_block") as optimize_mock:
            with pytest.raises(ValueError, match="not present in the model"):
                AdaScale._apply_adascale(
                    sim, self._inputs(sim), stale_boundaries, num_iterations=1
                )

        optimize_mock.assert_not_called()


# MoE models whose torchscript export bakes a fixed expert-routing Split
# (sized to the experts hit while tracing).
# These fail basic ORT inference when routed to a different number of experts
_UNEXPORTABLE_MOE = {
    "Qwen2MoeConfig",
    "Glm4MoeConfig",
    "Qwen3NextConfig",
    "OlmoeConfig",
}


@pytest.mark.skip_on_windows_arm64("transformers is not available on Windows ARM64")
@pytest.mark.skip_on_windows_amd64(
    "insufficient disk for large ONNX export on Windows AMD64 runner"
)
@pytest.mark.parametrize(
    "config_attr, backend, detect_kwargs, _",
    list(_block_topology_params()),
)
def test_adascale_block_topologies(config_attr, backend, detect_kwargs, _):
    """Run AdaScale over the decoder blocks detected on each transformer topology."""
    if config_attr in _UNEXPORTABLE_MOE:
        pytest.skip(
            f"{config_attr}: export bakes a fixed expert-routing for MoE, fails ORT inference"
        )
    np.random.seed(0)
    torch.manual_seed(0)
    model, cfg = _build_block_topology_model(config_attr)
    onnx_model = export_onnx(model, sample_prefill_inputs(cfg), backend)
    end_points, *_ = _detect_from_config(config_attr, backend, detect_kwargs)
    inputs = [
        {
            t.name: tensor.numpy()
            for t, tensor in zip(onnx_model.graph.input, sample_prefill_inputs(cfg))
        }
    ]
    sim = aimet_onnx.QuantizationSimModel(
        onnx_model, param_type="int4", activation_type="int16"
    )
    sim.compute_encodings(inputs)
    output = sim.session.run(None, inputs[0])[0]
    # Smoke test for sampler, converter, reloading
    AdaScale._apply_adascale(
        sim, inputs, end_points, num_iterations=1, beta_gamma_lr=0.0, scales_lr=0.0
    )
    # Weights/encodings should be loaded back in original state
    output_after_adascale = sim.session.run(None, inputs[0])[0]
    assert np.allclose(output, output_after_adascale, rtol=1e-4, atol=5e-4)


@pytest.mark.skip_on_windows_arm64("transformers is not available on Windows ARM64")
@pytest.mark.skip_on_windows_amd64(
    "insufficient disk for large ONNX export on Windows AMD64 runner"
)
@pytest.mark.parametrize(
    "dtype",
    [
        torch.float32,
        torch.float16,
        # ORT's CPU EP has too few bfloat16 kernels to run the model
        pytest.param(torch.bfloat16, marks=pytest.mark.cuda),
    ],
    ids=["fp32", "fp16", "bf16"],
)
def test_adascale_e2e(
    add_genai_tests_path, offline_hf_configs, dtype, small_model: bool = True
):
    if dtype == torch.bfloat16 and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    from transformers import AutoConfig
    from GenAILab.qai_hub_lm.backends.onnx.llm import LLM_ONNX
    from GenAILab.qai_hub_lm.backends.onnx.export_utils import (
        get_model_checkpoint_path,
    )
    import random

    context_length = 32
    sequence_length = 16
    model_id = "Qwen/Qwen2-0.5B"
    model_cls = LLM_ONNX

    SEED = 20
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)

    llm_config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    if small_model:
        llm_config.num_hidden_layers = 2

    cache_dir = get_model_checkpoint_path(model_id)
    try:
        with force_random_weight_init(vocab_size=1024):
            entry = model_cls.instantiate_float_model(
                model_id,
                context_length,
                sequence_length,
                small_model=small_model,
                dtype=dtype,
            )
        # Analyze the float model, before it is quantized: the decoder-stack
        # structure is a property of the model itself, not of the sim.
        topology = analyze_llm_topology(entry.backbone, entry.config.model_type)
        collection = model_cls.instantiate_quantsim(entry, topology=topology)
        sim = collection.backbone

        onnx_weights_min_max = {}
        for initializer in sim.model.model.graph.initializer:
            weight_array = numpy_helper.to_array(initializer)
            onnx_weights_min_max[initializer.name] = {
                "min": float(np.min(weight_array)),
                "max": float(np.max(weight_array)),
            }
        adascale_model_config_dict["qwen2"].model_config = llm_config

        # Float inputs must match the exported graph's float dtype (fp16 when
        # ``dtype=torch.float16``); ORT rejects a dtype mismatch on session run.
        float_np_dtype = {
            torch.float32: np.float32,
            torch.float16: np.float16,
            torch.bfloat16: ml_dtypes.bfloat16,
        }[dtype]
        inputs = {
            "input_ids": np.random.randint(0, 100, size=(1, 16), dtype=np.int32),
            "attention_mask": np.random.randint(0, 100, size=(1, 1, 16, 32)).astype(
                float_np_dtype
            ),
            "position_ids": np.arange(0, 16).reshape(1, 16).astype(np.int32),
            "past_key_0_in": np.zeros((1, 2, 16, 64)).astype(float_np_dtype),
            "past_value_0_in": np.zeros((1, 2, 16, 64)).astype(float_np_dtype),
            "past_key_1_in": np.zeros((1, 2, 16, 64)).astype(float_np_dtype),
            "past_value_1_in": np.zeros((1, 2, 16, 64)).astype(float_np_dtype),
        }

        # Create a copy of the weights before applying AdaScale
        original_weights = {}
        for initializer in sim.model.model.graph.initializer:
            weight_array = numpy_helper.to_array(initializer)
            original_weights[initializer.name] = weight_array.copy()

        # Two iterations move the weights by ~0.15%, under half a bfloat16 step, so
        # bfloat16 weights would round back to their original values.
        AdaScale.apply_adascale(
            sim,
            [inputs],
            adascale_model_config_dict["qwen2"],
            num_iterations=20 if dtype == torch.bfloat16 else 2,
            topology=topology,
        )

        linear_list = [
            key for key in sim.qc_quantize_op_dict.keys() if "onnx::MatMul" in key
        ]

        # Dropping the last linear layers since that is always the LM head, which is not modified by adascale
        param_list = linear_list[:-1]

        # Verify that the encodings are frozen for the parameters modified by AdaScale
        for param in param_list:
            assert sim.qc_quantize_op_dict[param]._is_encoding_frozen

        for initializer in sim.model.model.graph.initializer:
            if initializer.name in param_list:
                weight_array = numpy_helper.to_array(initializer)
                assert not np.all(original_weights[initializer.name] == weight_array)
            else:
                weight_array = numpy_helper.to_array(initializer)
                assert np.all(original_weights[initializer.name] == weight_array)

        assert len(sim.model.model.graph.output)
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)


@pytest.mark.skip_on_windows_arm64("transformers is not available on Windows ARM64")
@pytest.mark.skip_on_windows_amd64(
    "insufficient disk for large ONNX export on Windows AMD64 runner"
)
def test_adascale_e2e_fp16_qwen3_bf16_upcast(
    add_genai_tests_path, offline_hf_configs, small_model: bool = True
):
    """Regression test for the fp16 AdaScale accuracy-collapse fix.

    Qwen3 places extra RMSNorms (q_norm/k_norm) on Q/K *before* RoPE. At fp16
    export, their ``.to(input_dtype)`` epilogue traces to a ``Cast(FLOAT16)``
    node feeding RoPE's plain elementwise multiplies (``q * cos``,
    ``rotate_half(q) * sin``) -- ops ``torch.autocast(bfloat16)`` does not
    normalize. Qwen2 (used by ``test_adascale_e2e`` above) lacks q_norm/k_norm
    and doesn't hit this path, so it can't catch a regression here.

    This asserts that AdaScale's fp16 path on a Qwen3 block actually invokes
    ``_retarget_fp16_casts_to_bf16``, that doing so leaves no Cast leaf
    still targeting fp16, and that training completes with finite,
    non-collapsed weights for the params it touched (guarding against the
    original bug: fp16 Adam second-moment underflow silently vanishing or
    diverging the update).
    """
    from transformers import AutoConfig
    from GenAILab.qai_hub_lm.backends.onnx.llm import LLM_ONNX
    from GenAILab.qai_hub_lm.backends.onnx.export_utils import (
        get_model_checkpoint_path,
    )
    import random
    from aimet_onnx.adascale import (
        adascale_optimizer as adascale_optimizer_module,
    )

    context_length = 32
    sequence_length = 16
    model_id = "Qwen/Qwen3-0.6B"
    dtype = torch.float16
    model_cls = LLM_ONNX

    SEED = 20
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)

    llm_config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    if small_model:
        llm_config.num_hidden_layers = 2

    cache_dir = get_model_checkpoint_path(model_id)
    try:
        with force_random_weight_init(vocab_size=1024):
            entry = model_cls.instantiate_float_model(
                model_id,
                context_length,
                sequence_length,
                small_model=small_model,
                dtype=dtype,
            )
        # Analyze the float model, before it is quantized: the decoder-stack
        # structure is a property of the model itself, not of the sim.
        topology = analyze_llm_topology(entry.backbone, entry.config.model_type)
        collection = model_cls.instantiate_quantsim(entry, topology=topology)
        sim = collection.backbone
        adascale_model_config_dict["qwen3"].model_config = llm_config

        # Qwen3-0.6B: num_key_value_heads=8, head_dim=128 (unlike Qwen2-0.5B's
        # 2 / 64 above) -- these come from the real HF config, not small_model.
        float_np_dtype = np.float16
        inputs = {
            "input_ids": np.random.randint(0, 100, size=(1, 16), dtype=np.int32),
            "attention_mask": np.random.randint(0, 100, size=(1, 1, 16, 32)).astype(
                float_np_dtype
            ),
            "position_ids": np.arange(0, 16).reshape(1, 16).astype(np.int32),
            "past_key_0_in": np.zeros((1, 8, 16, 128)).astype(float_np_dtype),
            "past_value_0_in": np.zeros((1, 8, 16, 128)).astype(float_np_dtype),
            "past_key_1_in": np.zeros((1, 8, 16, 128)).astype(float_np_dtype),
            "past_value_1_in": np.zeros((1, 8, 16, 128)).astype(float_np_dtype),
        }

        original_weights = {}
        for initializer in sim.model.model.graph.initializer:
            weight_array = numpy_helper.to_array(initializer)
            original_weights[initializer.name] = weight_array.copy()

        # Track every block get_pt_block() converts: confirm the fp16 path
        # actually converts one, and that no Cast leaf in it still targets
        # fp16 (get_pt_block retargets the ONNX Cast(FLOAT16) nodes to
        # BFLOAT16 before onnx2torch conversion, so onnx2torch never bakes
        # in an fp16 target).
        converted_blocks = []
        real_get_pt_block = adascale_optimizer_module.get_pt_block

        def _tracking_get_pt_block(*args, **kwargs):
            pytorch_block, param_map = real_get_pt_block(*args, **kwargs)
            converted_blocks.append(pytorch_block)
            return pytorch_block, param_map

        with patch.object(
            adascale_optimizer_module,
            "get_pt_block",
            side_effect=_tracking_get_pt_block,
        ):
            AdaScale.apply_adascale(
                sim,
                [inputs],
                adascale_model_config_dict["qwen3"],
                num_iterations=2,
                topology=topology,
            )

        assert converted_blocks, (
            "AdaScale's fp16 path did not call get_pt_block; "
            "no block was converted as expected for an fp16 model."
        )
        for module in converted_blocks:
            for submod in module.modules():
                if "Cast" in type(submod).__name__:
                    assert getattr(submod, "torch_dtype", None) is not torch.float16, (
                        f"Cast leaf {submod} still targets fp16 after conversion; "
                        "its output can leak into elementwise ops autocast doesn't cover."
                    )

        linear_list = [
            key for key in sim.qc_quantize_op_dict.keys() if "onnx::MatMul" in key
        ]
        # Dropping the last linear layer since that is always the LM head, which is not modified by adascale
        param_list = linear_list[:-1]

        for param in param_list:
            assert sim.qc_quantize_op_dict[param]._is_encoding_frozen

        for initializer in sim.model.model.graph.initializer:
            weight_array = numpy_helper.to_array(initializer)
            if initializer.name in param_list:
                # Regression guard: the original bug had fp16 Adam moments
                # underflow to zero, silently vanishing or diverging the
                # update -- so beyond "changed", require the result stays
                # finite and isn't collapsed to all-zero.
                assert not np.all(original_weights[initializer.name] == weight_array)
                assert np.all(np.isfinite(weight_array))
                assert not np.all(weight_array == 0)
            else:
                assert np.all(original_weights[initializer.name] == weight_array)

        assert len(sim.model.model.graph.output)
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)


@pytest.mark.skip_on_windows_arm64("transformers is not available on Windows ARM64")
@pytest.mark.skip(reason="Too long to run in CI")
def test_qwen_adascale_e2e_ppl(add_genai_tests_path, small_model=False):
    """AdaScale test pipeline for qwen model"""
    from unittest.mock import patch

    with patch(
        "aimet_onnx.adascale.adascale_optimizer._DEBUG_NUM_PARTIAL_ITERATIONS",
        new=2,
    ):
        from transformers import AutoConfig
        from GenAILab.qai_hub_lm.backends.onnx.llm import LLM_ONNX
        from GenAILab.qai_hub_lm.models.generator import Generator
        from GenAILab.qai_hub_lm.backends.onnx.torch_onnx_interface import (
            TorchONNXInterface,
        )
        from GenAILab.bench.onnx.quant_recipes import _prefill_inputs
        from GenAILab.bench.datasets import Wikitext
        from GenAILab.bench.metrics import PPL

        context_length = 512
        sequence_length = 512
        model_id = "Qwen/Qwen2.5-0.5B"
        model_cls = LLM_ONNX

        llm_config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
        if small_model:
            llm_config.num_hidden_layers = 2

        entry = model_cls.instantiate_float_model(
            model_id, context_length, sequence_length, small_model=small_model
        )
        # Analyze the float model, before it is quantized: the decoder-stack
        # structure is a property of the model itself, not of the sim.
        topology = analyze_llm_topology(entry.backbone, entry.config.model_type)
        collection = model_cls.instantiate_quantsim(entry, topology=topology)
        sim = collection.backbone

        tokenizer = LLM_ONNX.instantiate_tokenizer(model_id)

        train_dataset = Wikitext.load_encoded_dataset(
            tokenizer, context_length, "train"
        )
        quantsim_with_torch_interface = TorchONNXInterface(sim, llm_config)
        generator = Generator(
            quantsim_with_torch_interface, tokenizer, sequence_length, context_length
        )

        inputs = _prefill_inputs(sim, generator, train_dataset, num_iterations=20)

        adascale_model_config_dict[
            generator.config.model_type
        ].model_config = llm_config

        for name in sim.activation_names:
            sim.qc_quantize_op_dict[name].enabled = False
        sim.compute_encodings(inputs)

        ppl_score_before_ada = PPL.evaluate(
            generator, tokenizer, context_length, num_iterations=50
        )
        print("PPL before Adascale: ", ppl_score_before_ada)

        AdaScale.apply_adascale(
            sim,
            inputs,
            adascale_model_config_dict[generator.config.model_type],
            num_iterations=1500,
            topology=topology,
        )

        sim.compute_encodings(inputs)
        ppl_score_after_ada = PPL.evaluate(
            generator, tokenizer, context_length, num_iterations=50
        )
        print("Computed PPL score after applying AdaScale", ppl_score_after_ada)
        assert ppl_score_before_ada > ppl_score_after_ada


class TestAdaScaleProgressLog:
    """Per-block progress stays at info; the phase split and memory are debug details."""

    @staticmethod
    def _sim_and_block():
        model = models_for_tests.simple_mlp_model(torch.float32)
        sim = QuantizationSimModel(model, param_type="int4", activation_type="int16")
        sim._compute_param_encodings(overwrite=False)
        gemms = [node for node in model.graph.node if node.op_type == "Gemm"]
        inputs = [
            {
                "input": np.random.default_rng(0)
                .standard_normal((4, 16))
                .astype(np.float32)
            }
        ]
        return sim, inputs, [(gemms[0].input[0], gemms[-1].output[0])]

    def test_phases_and_memory_are_logged_at_debug(self, caplog):
        """
        Given: One block
        When: AdaScale optimizes it
        Then: The per-block timing line at info has no phase split, and the phase split and
              memory lines are logged at debug
        """
        sim, inputs, block_end_points = self._sim_and_block()
        with caplog.at_level(logging.DEBUG, logger="AdaScale"):
            AdaScale._apply_adascale(sim, inputs, block_end_points, num_iterations=4)
        records = [r for r in caplog.records if r.name == "AdaScale"]
        took = [r for r in records if ": took " in r.getMessage()]
        assert len(took) == 1 and took[0].levelno == logging.INFO
        assert "train" not in took[0].getMessage()
        for marker in (": phases: ", ": memory: "):
            matching = [r for r in records if marker in r.getMessage()]
            assert len(matching) == 1 and matching[0].levelno == logging.DEBUG, marker
        done = [r.getMessage() for r in records if r.getMessage().startswith("Done: ")]
        assert done and done[0].startswith("Done: optimized 1 of 1 blocks")

    def test_summary_is_logged_when_a_block_fails(self, caplog):
        """
        Given: A block whose optimization raises
        When: AdaScale runs
        Then: The error propagates and the run summary still reports 0 of 1 blocks done
        """
        sim, inputs, block_end_points = self._sim_and_block()
        with (
            patch.object(
                AdaScale, "optimize_adascale_block", side_effect=RuntimeError("boom")
            ),
            caplog.at_level(logging.INFO, logger="AdaScale"),
            pytest.raises(RuntimeError, match="boom"),
        ):
            AdaScale._apply_adascale(sim, inputs, block_end_points, num_iterations=4)
        assert any(
            r.getMessage().startswith("Done: optimized 0 of 1 blocks")
            for r in caplog.records
        )


def test_per_channel_delta_offset_matches_scalar_path():
    """
    Given: Per-channel min/max covering ordinary symmetric ranges, non-negative ranges, zero and
           near-zero ranges
    When: Delta and offset are computed for all channels at once
    Then: Every channel matches calculate_delta_offset on its own scalars exactly, as Python
          numbers
    """
    from aimet_onnx.adascale.model_converter import _per_channel_delta_offset

    rng = np.random.default_rng(0)
    n = 4000
    mins = rng.standard_normal(n).astype(np.float32) * 0.05
    maxs = np.abs(rng.standard_normal(n).astype(np.float32)) * 0.05
    mins[:100] = np.abs(mins[:100])
    mins[100:200] = 0.0
    maxs[100:150] = 0.0
    mins[200:300] = maxs[200:300] = 0.0
    mins[300:400], maxs[300:400] = -1e-9, 1e-9
    mins[400:500] = -maxs[400:500]
    for bitwidth in (4, 8):
        deltas, offsets = _per_channel_delta_offset(mins, maxs, bitwidth)
        for i in range(n):
            delta, offset = calculate_delta_offset(
                min_val=mins[i],
                max_val=maxs[i],
                bitwidth=bitwidth,
                use_symmetric_encodings=True,
                use_strict_symmetric=False,
            )
            assert type(deltas[i]) is float
            assert deltas[i] == np.asarray(delta).item()
            assert offsets[i] == np.asarray(offset).item()


@pytest.mark.cuda
@pytest.mark.parametrize("on_device", [True, False])
def test_block_level_api_samples_on_device(on_device):
    """
    Given: A block optimized with its samples kept on the GPU, and with per-iteration copies
    When: AdaScale optimizes it
    Then: The weights and encodings it produces are identical
    """
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    from aimet_onnx.adascale import adascale_optimizer as opt

    results = []
    for flag in (on_device, not on_device):
        with patch.object(opt, "_fits_on_device", return_value=flag):
            torch.manual_seed(0)
            model = ModelWithConsecutiveLinearBlocks().eval()
            input_shape = (1, 3, 32, 64)
            torch.random.manual_seed(1)
            dummy_input = [torch.rand(input_shape), torch.rand(input_shape)]
            with tempfile.TemporaryDirectory() as tempdir:
                torch.onnx.export(
                    model,
                    dummy_input[0],
                    tempdir + "/model.onnx",
                    input_names=["input"],
                    output_names=["output"],
                    dynamo=False,
                )
                sim = QuantizationSimModel(
                    load_model(tempdir + "/model.onnx"),
                    [dummy_input],
                    config_file="htp_v73",
                    providers=["CUDAExecutionProvider"],
                )
            sim._compute_param_encodings(overwrite=False)
            sim_model = onnx_ir.from_proto(sim.model.model)
            onnx_ir.passes.common.TopologicalSortPass().call(sim_model)
            AdaScale.optimize_adascale_block(
                sim_model,
                sim.qc_quantize_op_dict,
                [[t.numpy()] for t in dummy_input],
                [[(t * 0.3).numpy()] for t in dummy_input],
                block_input_output_names=(["input"], ["/blocks.0/layer2/Add_output_0"]),
                num_iterations=5,
                device=torch.device("cuda"),
            )
            weights = {
                i.name: numpy_helper.to_array(onnx_ir.to_proto(i.const_value)).copy()
                for i in sim_model.graph.initializers.values()
            }
            encodings = {
                n: [e.delta for e in q.get_encodings()]
                for n, q in sim.qc_quantize_op_dict.items()
                if q.get_encodings()
            }
            results.append((weights, encodings))
    (w0, e0), (w1, e1) = results
    assert w0.keys() == w1.keys()
    for name in w0:
        np.testing.assert_array_equal(w0[name], w1[name])
    assert e0 == e1


def test_layer_with_non_finite_adascale_params_is_left_unchanged(caplog):
    """
    Given: A block of two linear layers where the first one's AdaScale params are NaN by the
           end of training (as a NaN gradient from the block's backward makes them)
    When: AdaScale copies the block's results back to the sim
    Then: That layer keeps the sim's weight and encodings and a warning names it, while the
          other layer is updated
    """
    from aimet_onnx.adascale import adascale_optimizer as opt

    model = models_for_tests.simple_mlp_model(torch.float32)
    # The float model's Gemms read the weight initializers directly (the sim's read their QDQ)
    gemms = [node for node in model.graph.node if node.op_type == "Gemm"]
    first, second = (node.input[1] for node in gemms)
    sim = QuantizationSimModel(model, param_type="int4", activation_type="int16")
    sim._compute_param_encodings(overwrite=False)
    inputs = [
        {"input": np.random.default_rng(0).standard_normal((4, 16)).astype(np.float32)}
    ]

    def weight(name):
        init = next(i for i in sim.model.model.graph.initializer if i.name == name)
        return numpy_helper.to_array(init).copy()

    def deltas(name):
        return [e.delta for e in sim.qc_quantize_op_dict[name].get_encodings()]

    before = {name: (weight(name), deltas(name)) for name in (first, second)}

    real_drop = opt._drop_non_finite_layers

    def poison_first_then_drop(pytorch_block, param_map, label):
        modules = dict(pytorch_block.named_modules())
        (pt_name,) = [n for n, onnx_name in param_map.items() if onnx_name == first]
        with torch.no_grad():
            modules[pt_name].param_quantizers["weight"].gamma.fill_(float("nan"))
        return real_drop(pytorch_block, param_map, label)

    with (
        patch.object(opt, "_drop_non_finite_layers", poison_first_then_drop),
        caplog.at_level(logging.WARNING, logger="AdaScale"),
    ):
        AdaScale._apply_adascale(
            sim, inputs, [(gemms[0].input[0], gemms[-1].output[0])], num_iterations=3
        )

    warnings = [
        r.getMessage() for r in caplog.records if "not finite" in r.getMessage()
    ]
    assert len(warnings) == 1 and first in warnings[0] and second not in warnings[0]
    np.testing.assert_array_equal(weight(first), before[first][0])
    assert deltas(first) == before[first][1]
    assert not np.array_equal(weight(second), before[second][0])
    assert np.isfinite(weight(second)).all() and all(np.isfinite(deltas(second)))
