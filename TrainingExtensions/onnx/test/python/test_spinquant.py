# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

import io
import logging
import shutil
import warnings
from types import SimpleNamespace
from typing import Optional
from unittest.mock import patch

import ml_dtypes
import numpy as np
import onnxruntime as ort
import scipy.linalg
import pytest
import torch
import torch.nn as nn
import onnx
import onnx_ir
from onnx import load_model, numpy_helper
from onnxruntime import GraphOptimizationLevel, InferenceSession, SessionOptions

from .models.test_models import RMSNorm
from .models import transformer_blocks
from .models.transformer_blocks import qwen3_causal_lm
from .models.style_decoders import (
    _H,
    _NUM_HEADS,
    _HEAD_DIM,
    _VOCAB,
    _B,
    _SEQ,
    _VIT_D,
    _VIT_N,
    _VIT_D_L,
    _attach_past_value_input,
    _export_to_onnx,
    _export_decoder_with_ids,
    _export_vit,
    _export_vlm_backbone,
    _fuse_rms_norms,
    _LlamaBlock,
    LlamaStyleDecoder,
    Qwen3StyleDecoder,
    Phi3StyleDecoder,
    Gemma3StyleDecoder,
    VLMBackbone,
    ViTEncoder,
    LayerNormViTEncoder,
    STRUCTURAL_MODEL_TYPE,
)
from .utils import (
    add_genai_tests_path,
    export_predicated_moe,
    force_random_weight_init,
    offline_hf_configs,
)
from aimet_onnx.common.utils import AimetLogger
from aimet_onnx.common.hadamard import get_hadamard_matrix
from aimet_onnx.ir_utils import static_tensor
from aimet_onnx.utils import (
    OrtInferenceSession,
    ParamUtils,
    _run_session_to_numpy,
    duplicate_shared_initializers,
    make_dummy_input,
)

from aimet_onnx.llm_topology.topology import analyze_llm_topology
from aimet_onnx.llm_topology.topology_types import LlmTopology
from aimet_onnx.llm_topology.ir_adapter import (
    IrLlmTopology,
    resolve_active_norms as _resolve_active_norms,
    resolve_topology,
)
from aimet_onnx.llm_topology.ir_analysis import (
    get_bias_value as _get_bias_value,
    get_weight_value as _get_weight_value,
)
from aimet_onnx.llm_topology.norm_detection import (
    find_active_norms,
)
from aimet_onnx.spinquant.model_analysis import (
    find_merger_linear2,
    find_r3_anchors,
)
from aimet_onnx.spinquant.transforms import (
    apply_transform as _apply_transform,
    fuse_norm_layers_into_linears,
    left_multiply as _left_multiply,
    right_multiply as _right_multiply,
)
from aimet_onnx.spinquant.passes.r1 import (
    _rotate_backbone,
    _rotate_external_embedding,
    _rotate_merger_linear2,
    _validate_merger_linear2,
)
from aimet_onnx.spinquant.transforms import rotation_primitives
from aimet_onnx.spinquant.transforms.rotation_primitives import (
    hadamard_rotation_matrix,
    infer_value_dtypes,
    insert_online_hadamard_node,
)
from aimet_onnx.spinquant import apply_spinquant
from aimet_onnx.spinquant import is_online_rotation_op

from aimet_onnx.prepare_passes.fix_node_names_in_dynamo_exported_onnx import (
    fix_node_names_pass,
)


def apply_r1_rotation(ir_model, role_map, backbone_hidden_size):
    """Test shim for the legacy ``apply_r1_rotation`` API."""
    _rotate_backbone(ir_model, role_map, hadamard_rotation_matrix(backbone_hidden_size))


def apply_r1_rotation_merger(merger_linear2, backbone_hidden_size):
    """Test shim for the legacy ``apply_r1_rotation_merger`` API."""
    _rotate_merger_linear2(
        merger_linear2, hadamard_rotation_matrix(backbone_hidden_size)
    )


def to_ir(model: onnx.ModelProto) -> onnx_ir.Model:
    """Faithful IR of ``model`` — the view SpinQuant mutates."""
    return onnx_ir.from_proto(model)


def write_back(model: onnx.ModelProto, ir_model: onnx_ir.Model) -> None:
    """Serialize a mutated IR back onto ``model``, as ``apply_spinquant`` does."""
    model.CopyFrom(onnx_ir.to_proto(ir_model))


def resolve_active_norms(model: onnx.ModelProto, ir_model: onnx_ir.Model):
    """Active norms of ``model``, resolved onto ``ir_model``."""
    return _resolve_active_norms(find_active_norms(model), ir_model)


def analyze_on_ir(model: onnx.ModelProto, ir_model: onnx_ir.Model) -> IrLlmTopology:
    """Topology of ``model``, resolved onto ``ir_model``."""
    return resolve_topology(
        analyze_llm_topology(model, STRUCTURAL_MODEL_TYPE), ir_model
    )


def weight_array(value) -> np.ndarray:
    """Materialize the static tensor behind an IR ``Value``."""
    return static_tensor(value).numpy()


AimetLogger.set_level_for_all_areas(logging.INFO)

# Keeps the real Qwen3 architecture (GQA, q/k norms, KV cache) and a realistic
# hidden_size, but shrinks the dimensions R1 does not care about
_QWEN3_SMALL = dict(
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=32,
    intermediate_size=128,
    vocab_size=_VOCAB,
)


def _export_to_onnx(
    module: nn.Module,
    dummy_input: torch.Tensor,
    opset: int = 17,
    do_constant_folding: bool = True,
):
    buf = io.BytesIO()
    torch.onnx.export(
        module.eval(),
        dummy_input,
        buf,
        input_names=["input"],
        output_names=["output"],
        opset_version=opset,
        do_constant_folding=do_constant_folding,
        dynamo=False,
    )
    buf.seek(0)
    return load_model(buf)


def _build_session(model: onnx.ModelProto):
    sess_options = SessionOptions()
    sess_options.graph_optimization_level = GraphOptimizationLevel.ORT_DISABLE_ALL
    return InferenceSession(
        path_or_bytes=model.SerializeToString(),
        sess_options=sess_options,
        providers=["CPUExecutionProvider"],
    )


def _pad_dummy_input(model: onnx.ModelProto, **named_inputs) -> dict:
    """Build a feed dict that satisfies every graph input.

    Caller-supplied entries in ``named_inputs`` win; dangling inputs (e.g. the
    ``past_value_0`` tensor we attach for head_dim derivation) get zero-filled
    placeholders. The graph never reads those, so the values are irrelevant.
    """
    feeds = dict(named_inputs)
    for graph_input in model.graph.input:
        if graph_input.name in feeds:
            continue
        shape = [
            d.dim_value if d.HasField("dim_value") else 1
            for d in graph_input.type.tensor_type.shape.dim
        ]
        np_dtype = onnx.helper.tensor_dtype_to_np_dtype(
            graph_input.type.tensor_type.elem_type
        )
        feeds[graph_input.name] = np.zeros(shape, dtype=np_dtype)
    return feeds


def _run_model(model: onnx.ModelProto, inp: np.ndarray) -> np.ndarray:
    session = _build_session(model)
    return session.run(None, _pad_dummy_input(model, input=inp))[0]


def _collect_pre_fusion_state(active_norms: list) -> dict:
    pre_fusion_state = {}
    for active_norm in active_norms:
        scale = weight_array(active_norm.scale).copy()

        downstream = {}
        for linear_node in active_norm.downstream_linears:
            weight_value, is_transposed = _get_weight_value(linear_node)
            if weight_value is None or static_tensor(weight_value) is None:
                continue
            downstream[weight_value.name] = (
                weight_array(weight_value).copy(),
                linear_node,
                is_transposed,
                weight_value,
            )

        if downstream:
            pre_fusion_state[active_norm.scale_name] = (
                scale,
                downstream,
                active_norm.scale,
            )

    return pre_fusion_state


def _verify_fusion(pre_state: dict):
    """
    When: fuse_norm_layers_into_linears has been called on the model.
    Then: every RMSNorm gamma initializer is reset to ones, and every downstream
          linear weight has been scaled by the corresponding pre-fusion gamma values.
    """
    assert pre_state

    for _, (scale_before, weights_before, scale_value) in pre_state.items():
        scale_after = weight_array(scale_value)
        assert np.array_equal(scale_after, np.ones_like(scale_after))

        for _, (
            w_before,
            linear_node,
            is_transposed,
            weight_value,
        ) in weights_before.items():
            w_after = weight_array(weight_value)
            scale_f64 = scale_before.astype(np.float64)

            if linear_node.op_type == "Conv":
                # W[out, in, *kernel]: absorb gamma along axis 1 (in_channels)
                bc = scale_f64.reshape(1, -1, *([1] * (w_before.ndim - 2)))
            elif is_transposed:
                # Gemm transB=1 or W→Transpose→MatMul: stored W[out, in], absorb along axis 1
                bc = scale_f64[None, :]
            else:
                # MatMul / Gemm transB=0: stored W[in, out], absorb along axis 0
                bc = scale_f64[:, None]

            w_expected = (bc * w_before.astype(np.float64)).astype(w_before.dtype)
            assert np.allclose(
                w_after,
                w_expected,
            )


def _collect_all_weights(role_map: IrLlmTopology) -> dict:
    """Snapshot every weight/bias the R1 rotation touches, keyed by tensor name."""
    weights = {}

    def _store(value):
        if value is not None and static_tensor(value) is not None:
            weights[value.name] = weight_array(value).copy()

    def _store_linear(node):
        _store(_get_weight_value(node)[0])
        _store(_get_bias_value(node))

    for node in role_map.embed_tokens:
        _store(node.inputs[0])
    for node in role_map.lm_head:
        _store_linear(node)
    for block in role_map.blocks:
        for node in (
            block.qkv.nodes + block.o_proj + block.gate_up.nodes + block.down_proj
        ):
            _store_linear(node)
    return weights


class RMSNormMatMul(nn.Module):
    """RMSNorm followed by torch.matmul — exports as MatMul (transB=0)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        mul_for_pow: bool,
        mul_rsqrt_pattern: str,
    ):
        super().__init__()
        self.norm = RMSNorm(
            in_features, mul_for_pow=mul_for_pow, mul_rsqrt_pattern=mul_rsqrt_pattern
        )
        self.W = nn.Parameter(torch.randn(in_features, out_features))

    def forward(self, x):
        return torch.matmul(self.norm(x), self.W)


class RMSNormLinear(nn.Module):
    """RMSNorm followed by nn.Linear — exports as Gemm with transB=1."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        mul_for_pow: bool,
        mul_rsqrt_pattern: str,
        bias: bool = False,
    ):
        super().__init__()
        self.norm = RMSNorm(
            in_features, mul_for_pow=mul_for_pow, mul_rsqrt_pattern=mul_rsqrt_pattern
        )
        self.linear = nn.Linear(in_features, out_features, bias=bias)

    def forward(self, x):
        return self.linear(self.norm(x))


class RMSNormProjectionLayers(nn.Module):
    """One RMSNorm feeding three independent Linear layers (Q / K / V pattern)."""

    def __init__(self, H: int, mul_for_pow: bool, mul_rsqrt_pattern: str):
        super().__init__()
        self.norm = RMSNorm(
            H, mul_for_pow=mul_for_pow, mul_rsqrt_pattern=mul_rsqrt_pattern
        )
        self.q = nn.Linear(H, H, bias=False)
        self.k = nn.Linear(H, H, bias=False)
        self.v = nn.Linear(H, H, bias=False)

    def forward(self, x):
        y = self.norm(x)
        return self.q(y) + self.k(y) + self.v(y)


class RMSNormConvViaTranspose(nn.Module):
    """SHA_Conv ConvInplaceLinear pattern"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        mul_for_pow: bool,
        mul_rsqrt_pattern: str,
    ):
        super().__init__()
        self.norm = RMSNorm(
            in_channels, mul_for_pow=mul_for_pow, mul_rsqrt_pattern=mul_rsqrt_pattern
        )
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False)

    def forward(self, x):  # x: [B, seq, in_channels]
        y = self.norm(x)  # [B, seq, in_channels]
        y = y.transpose(-1, -2)  # [B, in_channels, seq]  — Transpose in ONNX graph
        return self.conv(y)  # [B, out_channels, seq]


class RMSNormReshapeLinear(nn.Module):
    """RMSNorm(d_v) -> Reshape(1, s_sq*d_v) -> Gemm(s_sq*d_v)"""

    def __init__(
        self,
        d_v: int,
        s_sq: int,
        mul_for_pow: bool,
        mul_rsqrt_pattern: str,
    ):
        super().__init__()
        self.norm = RMSNorm(
            d_v, mul_for_pow=mul_for_pow, mul_rsqrt_pattern=mul_rsqrt_pattern
        )
        self.linear = nn.Linear(d_v * s_sq, d_v * s_sq, bias=True)

    def forward(self, x):
        y = self.norm(x)
        y = y.reshape(1, -1)
        return self.linear(y)


class TestFuseNormLayers:
    """Unit tests for fuse_norm_layers_into_linears.

    1. RMSNorm → MatMul  (via torch.matmul, transB=0)
    2. RMSNorm → Gemm    (via nn.Linear, transB=1)
    3. RMSNorm → MatMul  (via nn.Linear, transB=1)
    4. RMSNorm → three parallel Gemm ops  (Q / K / V)
    5. RMSNorm → Transpose → Conv  (SHA_Conv reshape-chain pattern)
    6. Non-affine RMSNorm (no gamma)  → no-op, weights unchanged
    7. RMSNorm → Reshape → Linear    (gamma tiling, VLM merger ln_q pattern)
    """

    IN = 8
    OUT = 6
    B, SEQ = 1, 4

    @pytest.mark.parametrize("mul_for_pow", [True, False])
    @pytest.mark.parametrize(
        "mul_rsqrt_pattern", ["mul_rsqrt", "div_sqrt", "mul_reciprocal_sqrt"]
    )
    def test_matmul(self, mul_for_pow, mul_rsqrt_pattern):
        """RMSNorm → MatMul[in_features, out_features]: gamma absorbed along axis 0 (in_features).

        nn.Linear with 3D input and do_constant_folding=True exports as
        MatMul[in_features, out_features], for which get_weight_value reports
        is_transposed=False.
        """
        torch.manual_seed(0)
        np.random.seed(0)
        module = RMSNormMatMul(self.IN, self.OUT, mul_for_pow, mul_rsqrt_pattern)
        x = np.random.randn(self.B, self.SEQ, self.IN).astype(np.float32)
        model = _export_to_onnx(module, torch.from_numpy(x))
        ir_model = to_ir(model)

        y_before = _run_model(model, x)
        active_norms = resolve_active_norms(model, ir_model)
        pre = _collect_pre_fusion_state(active_norms)
        fuse_norm_layers_into_linears(active_norms)
        _verify_fusion(pre)
        write_back(model, ir_model)
        assert np.allclose(_run_model(model, x), y_before, atol=1e-6)

    @pytest.mark.parametrize("mul_for_pow", [True, False])
    @pytest.mark.parametrize(
        "mul_rsqrt_pattern", ["mul_rsqrt", "div_sqrt", "mul_reciprocal_sqrt"]
    )
    def test_gemm_transb(self, mul_for_pow, mul_rsqrt_pattern):
        """RMSNorm → Gemm[out, H] transB=1: gamma absorbed along axis 1.

        nn.Linear with bias and 2D input exports as Gemm(transB=1), for which
        get_weight_value reports is_transposed=True.
        """
        torch.manual_seed(0)
        np.random.seed(0)
        module = RMSNormLinear(
            self.IN, self.OUT, mul_for_pow, mul_rsqrt_pattern, bias=True
        )
        x = np.random.randn(self.B, self.IN).astype(np.float32)
        model = _export_to_onnx(module, torch.from_numpy(x))
        ir_model = to_ir(model)

        y_before = _run_model(model, x)
        active_norms = resolve_active_norms(model, ir_model)
        pre = _collect_pre_fusion_state(active_norms)
        fuse_norm_layers_into_linears(active_norms)
        _verify_fusion(pre)
        write_back(model, ir_model)
        assert np.allclose(_run_model(model, x), y_before, atol=1e-6)

    @pytest.mark.parametrize("mul_for_pow", [True, False])
    @pytest.mark.parametrize(
        "mul_rsqrt_pattern", ["mul_rsqrt", "div_sqrt", "mul_reciprocal_sqrt"]
    )
    def test_matmul_transb(self, mul_for_pow, mul_rsqrt_pattern):
        """RMSNorm → MatMul[out_features, in_features] transB=1: gamma absorbed along axis 1.

        nn.Linear with 3D input and do_constant_folding=False exports as
        MatMul[out_features, in_features], for which get_weight_value reports
        is_transposed=True.
        """
        torch.manual_seed(0)
        np.random.seed(0)
        module = RMSNormLinear(
            self.IN, self.OUT, mul_for_pow, mul_rsqrt_pattern, bias=False
        )
        x = np.random.randn(self.B, self.SEQ, self.IN).astype(np.float32)
        model = _export_to_onnx(module, torch.from_numpy(x), do_constant_folding=False)
        ir_model = to_ir(model)

        y_before = _run_model(model, x)
        active_norms = resolve_active_norms(model, ir_model)
        pre = _collect_pre_fusion_state(active_norms)
        fuse_norm_layers_into_linears(active_norms)
        _verify_fusion(pre)
        write_back(model, ir_model)
        assert np.allclose(_run_model(model, x), y_before, atol=1e-6)

    @pytest.mark.parametrize("mul_for_pow", [True, False])
    @pytest.mark.parametrize(
        "mul_rsqrt_pattern", ["mul_rsqrt", "div_sqrt", "mul_reciprocal_sqrt"]
    )
    def test_multiple_downstream_linears(self, mul_for_pow, mul_rsqrt_pattern):
        """One norm scale Mul feeds three Gemm ops — all must be fused."""
        torch.manual_seed(0)
        np.random.seed(0)
        module = RMSNormProjectionLayers(self.IN, mul_for_pow, mul_rsqrt_pattern)
        x = np.random.randn(self.B, self.SEQ, self.IN).astype(np.float32)
        model = _export_to_onnx(module, torch.from_numpy(x))
        ir_model = to_ir(model)

        y_before = _run_model(model, x)
        active_norms = resolve_active_norms(model, ir_model)
        pre = _collect_pre_fusion_state(active_norms)
        assert len(next(iter(pre.values()))[1]) == 3
        fuse_norm_layers_into_linears(active_norms)
        _verify_fusion(pre)
        write_back(model, ir_model)
        assert np.allclose(_run_model(model, x), y_before, atol=1e-6)

    @pytest.mark.parametrize("mul_for_pow", [True, False])
    @pytest.mark.parametrize(
        "mul_rsqrt_pattern", ["mul_rsqrt", "div_sqrt", "mul_reciprocal_sqrt"]
    )
    def test_conv_via_reshape_chain(self, mul_for_pow, mul_rsqrt_pattern):
        """scale_Mul → Transpose → Conv1d: gamma absorbed along Conv axis 1 (in_channels)."""
        torch.manual_seed(0)
        np.random.seed(0)
        module = RMSNormConvViaTranspose(
            self.IN, self.OUT, mul_for_pow, mul_rsqrt_pattern
        )
        x = np.random.randn(self.B, self.SEQ, self.IN).astype(np.float32)
        model = _export_to_onnx(module, torch.from_numpy(x))
        ir_model = to_ir(model)

        y_before = _run_model(model, x)
        active_norms = resolve_active_norms(model, ir_model)
        pre = _collect_pre_fusion_state(active_norms)
        fuse_norm_layers_into_linears(active_norms)
        _verify_fusion(pre)
        write_back(model, ir_model)
        assert np.allclose(_run_model(model, x), y_before, atol=1e-6)

    @pytest.mark.parametrize("mul_for_pow", [True, False])
    @pytest.mark.parametrize(
        "mul_rsqrt_pattern", ["mul_rsqrt", "div_sqrt", "mul_reciprocal_sqrt"]
    )
    def test_non_affine_norm_no_op(self, mul_for_pow, mul_rsqrt_pattern):
        """RMSNorm without a scale weight leaves all downstream weights unchanged."""
        torch.manual_seed(0)
        np.random.seed(0)

        class NoGammaNormLinear(nn.Module):
            def __init__(self, mul_for_pow, mul_rsqrt_pattern):
                super().__init__()
                self.norm = RMSNorm(
                    TestFuseNormLayers.IN,
                    elementwise_affine=False,
                    mul_for_pow=mul_for_pow,
                    mul_rsqrt_pattern=mul_rsqrt_pattern,
                )
                self.linear = nn.Linear(
                    TestFuseNormLayers.IN, TestFuseNormLayers.OUT, bias=False
                )

            def forward(self, x):
                return self.linear(self.norm(x))

        x = np.random.randn(self.B, self.SEQ, self.IN).astype(np.float32)
        module = NoGammaNormLinear(mul_for_pow, mul_rsqrt_pattern)
        model = _export_to_onnx(module, torch.from_numpy(x))
        w_name = next(t.name for t in model.graph.initializer)
        w_before = numpy_helper.to_array(
            ParamUtils.get_param_by_name(model, w_name)
        ).copy()

        y_before = _run_model(model, x)
        ir_model = to_ir(model)
        fuse_norm_layers_into_linears(resolve_active_norms(model, ir_model))

        w_after = numpy_helper.to_array(ParamUtils.get_param_by_name(model, w_name))
        assert np.array_equal(w_after, w_before)
        assert np.allclose(_run_model(model, x), y_before, atol=1e-6)

    @pytest.mark.parametrize("mul_for_pow", [True, False])
    @pytest.mark.parametrize(
        "mul_rsqrt_pattern", ["mul_rsqrt", "div_sqrt", "mul_reciprocal_sqrt"]
    )
    def test_gamma_tiling(self, mul_for_pow, mul_rsqrt_pattern):
        """RMSNorm(d_v) -> Reshape -> Gemm(s_sq*d_v): gamma tiled s_sq times before fusion."""
        d_v = 4
        s_sq = 2
        torch.manual_seed(0)
        np.random.seed(0)
        module = RMSNormReshapeLinear(d_v, s_sq, mul_for_pow, mul_rsqrt_pattern)
        x = np.random.randn(s_sq, d_v).astype(np.float32)
        model = _export_to_onnx(module, torch.from_numpy(x))
        ir_model = to_ir(model)

        y_before = _run_model(model, x)

        # Collect pre-fusion state manually: gamma is [d_v] but weight in_features is s_sq*d_v
        active_norms = resolve_active_norms(model, ir_model)
        assert len(active_norms) == 1
        gamma_before = weight_array(active_norms[0].scale).copy()
        assert gamma_before.shape == (d_v,)

        linear_nodes = active_norms[0].downstream_linears
        assert len(linear_nodes) == 1
        weight_value, is_transposed = _get_weight_value(linear_nodes[0])
        W_before = weight_array(weight_value).copy()
        in_features = W_before.shape[1] if is_transposed else W_before.shape[0]
        assert in_features == d_v * s_sq

        """
        When: fuse_norm_layers_into_linears is applied
        Then: Gamma must be reset to ones (original d_v shape),
         weight must be scaled by gamma tiled s_sq times
        """

        fuse_norm_layers_into_linears(active_norms)

        gamma_after = weight_array(active_norms[0].scale)
        assert np.array_equal(gamma_after, np.ones(d_v, dtype=gamma_before.dtype))

        gamma_tiled = np.tile(gamma_before.astype(np.float64), s_sq)
        W_after = weight_array(weight_value)
        if is_transposed:
            # Gemm transB=1: stored W[out, in], gamma absorbed along axis 1
            W_expected = (gamma_tiled[None, :] * W_before.astype(np.float64)).astype(
                W_before.dtype
            )
        else:
            # MatMul: stored W[in, out], gamma absorbed along axis 0
            W_expected = (gamma_tiled[:, None] * W_before.astype(np.float64)).astype(
                W_before.dtype
            )
        assert np.allclose(W_after, W_expected)
        write_back(model, ir_model)
        assert np.allclose(_run_model(model, x), y_before)


class TestFindMergerLinear2:
    """Tests for spinquant.model_analysis.find_merger_linear2 on ViT encoders."""

    @pytest.mark.parametrize("fuse_rmsnorm", [False, True])
    def test_find_merger_linear2_rmsorm_vit(self, fuse_rmsnorm):
        """ViTEncoder (RMSNorm blocks + PatchMerger): find_merger_linear2 returns linear_fc2."""
        torch.manual_seed(0)
        model = _export_vit(ViTEncoder())
        if fuse_rmsnorm:
            model = _fuse_rms_norms(model)
        ir_model = to_ir(model)

        """
        When: find_merger_linear2 is called on a ViT with a PatchMerger.
        Then: exactly 1 merger_linear2 op (linear_fc2) detected as the leaf weighted linear.
        """
        merger_linear2 = find_merger_linear2(ir_model)

        assert len(merger_linear2) == 1
        assert merger_linear2[0].op_type in ("MatMul", "Gemm")

    def test_find_merger_linear2_layernorm_vit(self):
        """Qwen3-VL style (LayerNorm): find_merger_linear2 detects the single output projection."""
        torch.manual_seed(0)
        model = _export_vit(LayerNormViTEncoder())
        ir_model = to_ir(model)

        """
        When: find_merger_linear2 is called on a ViT with LayerNorm (no active RMSNorms).
        Then: exactly 1 merger_linear2 op detected (leaf linear / graph output).
        """
        merger_linear2 = find_merger_linear2(ir_model)

        assert len(merger_linear2) == 1
        assert merger_linear2[0].op_type in ("MatMul", "Gemm")


class TestApplyR1Rotation:
    """Tests for apply_r1_rotation."""

    @pytest.mark.parametrize(
        "decoder_cls",
        [
            LlamaStyleDecoder,
            lambda: LlamaStyleDecoder(bias=True),
            Qwen3StyleDecoder,
            Phi3StyleDecoder,
        ],
        ids=["llama", "llama_bias", "qwen3", "phi3"],
    )
    def test_output_preserved_after_rotation(self, decoder_cls):
        """Model output must be numerically same before and after R1 rotation."""
        torch.manual_seed(0)
        np.random.seed(0)
        model = _export_decoder_with_ids(decoder_cls())
        ir_model = to_ir(model)

        active_norms = resolve_active_norms(model, ir_model)
        role_map = analyze_on_ir(model, ir_model)

        """
        When: fuse_norm_layers_into_linears is applied
        Then: RMSNorm's scale weight (gamma) is fused into downstream linear layers.
        """
        fuse_norm_layers_into_linears(active_norms)
        write_back(model, ir_model)

        token_ids = np.random.randint(0, _VOCAB, (_B, _SEQ)).astype(np.int64)
        y_before = _run_model(model, token_ids)

        """
        When: apply_r1_rotation is applied
        Then: Model output is preserved numerically after rotation (R1 @ R1^T = I).
        """
        apply_r1_rotation(ir_model, role_map, backbone_hidden_size=_H)
        write_back(model, ir_model)

        y_after = _run_model(model, token_ids)
        assert np.allclose(y_after, y_before, atol=1e-5)

    @pytest.mark.parametrize(
        "decoder_cls",
        [
            LlamaStyleDecoder,
            lambda: LlamaStyleDecoder(bias=True),
            Qwen3StyleDecoder,
            Phi3StyleDecoder,
        ],
        ids=["llama", "llama_bias", "qwen3", "phi3"],
    )
    def test_double_rotation_recovers_original_weights(self, decoder_cls):
        """Applying R1 rotation twice must recover the original weights (R1 @ R1^T = I)."""
        torch.manual_seed(0)
        model = _export_decoder_with_ids(decoder_cls())
        ir_model = to_ir(model)

        active_norms = resolve_active_norms(model, ir_model)
        role_map = analyze_on_ir(model, ir_model)
        fuse_norm_layers_into_linears(active_norms)
        weights_original = _collect_all_weights(role_map)

        """
        When: apply_r1_rotation is applied twice
        Then: Linear layer weights are recovered.
        """
        apply_r1_rotation(ir_model, role_map, backbone_hidden_size=_H)
        apply_r1_rotation(ir_model, role_map, backbone_hidden_size=_H)

        weights_recovered = _collect_all_weights(role_map)
        for name, W_orig in weights_original.items():
            W_rec = weights_recovered[name]
            assert np.allclose(W_rec, W_orig, atol=1e-5)

    def test_right_multiply_formula(self):
        """_right_multiply: W_new = W @ R."""
        np.random.seed(0)
        H = 8
        R = np.array(scipy.linalg.hadamard(H) / np.sqrt(H), dtype=np.float64)

        # 2D [out, in], axis=1 - reading
        W = np.random.randn(5, H)
        assert np.allclose(_right_multiply(W, R, axis=1), W @ R)

        # 2D [in, out], axis=-1 - writing, (out=H, rotated on output side)
        W = np.random.randn(5, H)
        assert np.allclose(_right_multiply(W, R, axis=-1), W @ R)

        # Conv [out, in, k], axis=1 - reading
        W = np.random.randn(4, H, 3)
        expected = (W.transpose(0, 2, 1) @ R).transpose(0, 2, 1)
        assert np.allclose(_right_multiply(W, R, axis=1), expected)

    def test_left_multiply_formula(self):
        """_left_multiply: W_new = R^T @ W."""
        np.random.seed(0)
        H = 8
        R = np.array(scipy.linalg.hadamard(H) / np.sqrt(H), dtype=np.float64)

        # 2D [out, in], axis=0 - writing
        W = np.random.randn(H, 5)
        assert np.allclose(_left_multiply(W, R, axis=0), R.T @ W)

        # 2D [in, out], axis=0 - reading
        W = np.random.randn(H, 5)
        assert np.allclose(_left_multiply(W, R, axis=0), R.T @ W)

        # Conv [out, in, k], axis=0 - writing
        W = np.random.randn(H, 4, 3)
        expected = (R.T @ W.reshape(W.shape[0], -1)).reshape(W.shape)
        assert np.allclose(_left_multiply(W, R, axis=0), expected)

    def test_right_and_left_multiply_twice(self):
        """Applying the same multiply twice with R then R^T recovers W (R @ R^T = I)."""
        np.random.seed(0)
        H = 8
        R = np.array(scipy.linalg.hadamard(H) / np.sqrt(H), dtype=np.float64)
        W = np.random.randn(H, H)

        """
        When: _right_multiply is applied with R then R^T on the same axis, and
              _left_multiply is applied with R then R^T on the same axis.
        Then: The rotated weights is same as original weights.
        """
        assert np.allclose(
            _right_multiply(_right_multiply(W, R, axis=1), R.T, axis=1), W
        )
        assert np.allclose(_left_multiply(_left_multiply(W, R, axis=0), R.T, axis=0), W)

    @pytest.mark.parametrize(
        "vit_cls,vit_input_shape",
        [
            (ViTEncoder, (_VIT_N, _VIT_D)),
            (LayerNormViTEncoder, (_VIT_N, _VIT_D)),
        ],
        ids=["rmsnorm_vit", "layernorm_vit"],
    )
    def test_merger_output_rotated_by_r_l(self, vit_cls, vit_input_shape):
        """apply_r1_rotation_merger: ViT output must equal y_before @ R_L."""
        torch.manual_seed(0)
        np.random.seed(0)
        model = _export_vit(vit_cls())
        ir_model = to_ir(model)
        merger_linear2 = find_merger_linear2(ir_model)

        x = np.random.randn(*vit_input_shape).astype(np.float32)
        y_before = _run_model(model, x)

        """
        When: apply_r1_rotation_merger is applied to merger_linear2 with R_L.
        Then: output equals y_before @ R_L (merger_linear2 writes into R_L-rotated language space).
        """
        apply_r1_rotation_merger(merger_linear2, backbone_hidden_size=_VIT_D_L)
        write_back(model, ir_model)

        R_L = (get_hadamard_matrix(_VIT_D_L) / np.sqrt(_VIT_D_L)).astype(np.float32)
        y_after = _run_model(model, x)
        assert np.allclose(y_after, y_before @ R_L)

    @pytest.mark.parametrize(
        "vit_cls",
        [ViTEncoder, LayerNormViTEncoder],
        ids=["rmsnorm_vit", "layernorm_vit"],
    )
    def test_merger_double_rotation_recovers_weights(self, vit_cls):
        """Applying apply_r1_rotation_merger twice must recover the original merger_linear2 weight."""
        torch.manual_seed(0)
        model = _export_vit(vit_cls())
        ir_model = to_ir(model)
        merger_linear2 = find_merger_linear2(ir_model)

        weights_original = {
            t.name: numpy_helper.to_array(t).copy() for t in model.graph.initializer
        }

        """
        When: apply_r1_rotation_merger is applied twice.
        Then: all initializers are recovered (R @ R^T = I).
        """
        apply_r1_rotation_merger(merger_linear2, backbone_hidden_size=_VIT_D_L)
        apply_r1_rotation_merger(merger_linear2, backbone_hidden_size=_VIT_D_L)
        write_back(model, ir_model)

        for name, W_orig in weights_original.items():
            W_rec = numpy_helper.to_array(ParamUtils.get_param_by_name(model, name))
            assert np.allclose(W_rec, W_orig, atol=1e-5)

    def test_validate_merger_linear2_wrong_shape_raises(self):
        """_validate_merger_linear2 must raise RuntimeError when backbone_hidden_size doesn't match."""
        torch.manual_seed(0)
        model = _export_vit(ViTEncoder())
        ir_model = to_ir(model)
        merger_linear2 = find_merger_linear2(ir_model)

        """
        When: _validate_merger_linear2 is called with wrong backbone_hidden_size.
        Then: RuntimeError is raised.
        """
        with pytest.raises(RuntimeError):
            _validate_merger_linear2(merger_linear2, backbone_hidden_size=_VIT_D_L + 1)


_R2_DECODER_PARAMS = [
    pytest.param(LlamaStyleDecoder, id="llama"),
    pytest.param(lambda: LlamaStyleDecoder(bias=True), id="llama_bias"),
    pytest.param(Qwen3StyleDecoder, id="qwen3"),
]


class TestApplyR2Rotation:
    """Tests for R2RotationPass."""

    @pytest.mark.parametrize("decoder_cls", _R2_DECODER_PARAMS)
    def test_r2_alone_preserves_output(self, decoder_cls):
        """R2 alone must preserve model output (it cancels through softmax(QK^T)V)."""
        torch.manual_seed(0)
        np.random.seed(0)
        model = _export_decoder_with_ids(decoder_cls())
        token_ids = np.random.randint(0, _VOCAB, (_B, _SEQ)).astype(np.int64)
        y_before = _run_model(model, token_ids)

        apply_spinquant(model, enable_r1=False, enable_r2=True)

        y_after = _run_model(model, token_ids)
        assert np.allclose(y_after, y_before, atol=1e-5)

    @pytest.mark.parametrize("decoder_cls", _R2_DECODER_PARAMS)
    def test_r2_twice_recovers_original_output(self, decoder_cls):
        """Applying R2 twice must recover the original output (R2 @ R2^T = I per head)."""
        torch.manual_seed(0)
        np.random.seed(0)
        model = _export_decoder_with_ids(decoder_cls())
        token_ids = np.random.randint(0, _VOCAB, (_B, _SEQ)).astype(np.int64)
        y_before = _run_model(model, token_ids)

        apply_spinquant(model, enable_r1=False, enable_r2=True)
        apply_spinquant(model, enable_r1=False, enable_r2=True)

        y_after = _run_model(model, token_ids)
        assert np.allclose(y_after, y_before, atol=1e-5)

    @pytest.mark.parametrize("decoder_cls", _R2_DECODER_PARAMS)
    def test_r1_then_r2_preserves_output(self, decoder_cls):
        """R1 + R2 stacked must preserve model output: R1 acts on hidden, R2 on head_dim."""
        torch.manual_seed(0)
        np.random.seed(0)
        model = _export_decoder_with_ids(decoder_cls())
        token_ids = np.random.randint(0, _VOCAB, (_B, _SEQ)).astype(np.int64)
        y_before = _run_model(model, token_ids)

        apply_spinquant(model, enable_r1=True, enable_r2=True)

        y_after = _run_model(model, token_ids)
        assert np.allclose(y_after, y_before, atol=1e-5)

    def test_r2_rejects_fused_qkv_at_validate(self):
        """apply_spinquant with R2 on a Phi3-style model must error before mutating."""
        torch.manual_seed(0)
        np.random.seed(0)
        model = _export_decoder_with_ids(Phi3StyleDecoder())

        with pytest.raises(ValueError, match="R2 rotation"):
            apply_spinquant(model, enable_r1=False, enable_r2=True)


_R3_DECODER_PARAMS = [
    pytest.param(LlamaStyleDecoder, id="llama"),
    pytest.param(lambda: LlamaStyleDecoder(bias=True), id="llama_bias"),
]


def _attach_past_key_concats(model: onnx.ModelProto) -> onnx.ModelProto:
    """Inject ``past_key_<i>`` graph inputs and matching Concats on each block's K path.

    Real HF exports place the past-key Concat where ``head_dim`` is the last
    axis, so R3's MatMul-on-last-axis rotates the right thing. Torch's ONNX
    exporter fuses our test model's two K transposes (``transpose(1,2) ->
    transpose(-1,-2)``) into one Transpose with ``perm=[0,2,3,1]``, leaving no
    place on the K path where head_dim is last and head_idx isn't.

    Workaround: splice the Concat BEFORE the fused Transpose (right after the
    Reshape). At that point the layout is ``[B, S, H, D]`` so head_dim is the
    last axis. We concat on the seq axis (``axis=1``) with past_seq=0.
    """

    def _find_consumer(tensor_name: str, op_type: str) -> Optional[onnx.NodeProto]:
        for n in model.graph.node:
            if n.op_type == op_type and tensor_name in n.input:
                return n
        return None

    block_idx = 0
    while True:
        k_matmul = next(
            (
                n
                for n in model.graph.node
                if n.op_type == "MatMul"
                and n.name.endswith(f"/block{block_idx}/k/MatMul")
            ),
            None,
        )
        if k_matmul is None:
            break

        reshape = _find_consumer(k_matmul.output[0], "Reshape")
        assert reshape is not None, f"block{block_idx} K Reshape not found"

        reshape_out = reshape.output[0]
        new_reshape_out = f"{reshape_out}_pre_pkconcat"
        reshape.output[0] = new_reshape_out

        past_key_name = f"past_key_{block_idx}"
        # Layout at insertion point is [B, S, H, D] (post-Reshape, pre-Transpose).
        past_key = onnx.helper.make_tensor_value_info(
            name=past_key_name,
            elem_type=onnx.TensorProto.FLOAT,
            shape=[_B, 0, _NUM_HEADS, _HEAD_DIM],
        )
        model.graph.input.append(past_key)

        concat_node = onnx.helper.make_node(
            op_type="Concat",
            inputs=[past_key_name, new_reshape_out],
            outputs=[reshape_out],
            name=f"block{block_idx}_past_key_concat",
            axis=1,
        )
        nodes = model.graph.node
        for idx, node in enumerate(nodes):
            if node is reshape:
                nodes.insert(idx + 1, concat_node)
                break
        block_idx += 1
    assert block_idx > 0, "no decoder blocks found in model"
    return model


def _export_decoder_with_pkv(module: nn.Module) -> onnx.ModelProto:
    """Export a decoder and attach ``past_key_<i>`` Concats so R3 has anchors."""
    return _attach_past_key_concats(_export_decoder_with_ids(module))


class TestApplyR3Rotation:
    """Tests for R3RotationPass (online Hadamard on Q/K paths into QK^T)."""

    @pytest.mark.parametrize("decoder_cls", _R3_DECODER_PARAMS)
    def test_r3_alone_preserves_output(self, decoder_cls):
        """R3 alone must preserve model output ((Q@H)(K@H)^T = QK^T cancels in float).

        Purpose: R3 inserts an online Hadamard H on both the Q and K paths feeding
            QK^T. Because (Q@H)(K@H)^T == Q@(H@H^T)@K^T == QK^T, the rotation is a
            mathematical no-op in float — this guards that the graph splice is
            value-preserving and didn't rotate only one side.
        Pass criteria: float output of the R3-rotated model (quantizers removed)
            matches the pre-rotation output within atol=1e-5.
        """
        torch.manual_seed(0)
        np.random.seed(0)
        model = _export_decoder_with_pkv(decoder_cls())
        token_ids = np.random.randint(0, _VOCAB, (_B, _SEQ)).astype(np.int64)
        y_before = _run_model(model, token_ids)

        apply_spinquant(model, enable_r1=False, enable_r3=True)

        y_after = _run_model(model, token_ids)
        # Pass: R3 cancels through QK^T, so output is numerically unchanged.
        assert np.allclose(y_after, y_before, atol=1e-5)

    @pytest.mark.parametrize("decoder_cls", _R3_DECODER_PARAMS)
    def test_r3_inserts_two_matmuls_per_block(self, decoder_cls):
        """R3 must add 4 new MatMul nodes (2 blocks × {Q-side, K-side}).

        Purpose: structural check that R3 actually splices the online Hadamard
            into the graph on both Q and K paths, in every decoder block — not a
            numerical check. Each rotation is a MatMul node tagged with ``_R3``.
        Pass criteria: exactly 4 MatMul nodes whose name contains ``_R3`` exist
            (2 blocks × {Q-side, K-side}).
        """
        torch.manual_seed(0)
        np.random.seed(0)
        model = _export_decoder_with_pkv(decoder_cls())

        apply_spinquant(model, enable_r1=False, enable_r3=True)

        n_r3_matmuls = sum(
            1 for n in model.graph.node if "_R3" in n.name and n.op_type == "MatMul"
        )
        # Pass: one Q-side + one K-side Hadamard MatMul per block, 2 blocks → 4.
        assert n_r3_matmuls == 4

    @pytest.mark.skip_on_windows_arm64("transformers is not available on Windows ARM64")
    @pytest.mark.parametrize("layout", ["mha", "gqa"])
    def test_r3_inserts_two_matmuls_per_block_qwen3(self, layout):
        """R3 via apply_spinquant must add 2*num_layers MatMuls on a real Qwen3 graph.

        Purpose: structural check that R3 actually splices the online Hadamard
            into the graph on both Q and K paths, in every decoder block — not a
            numerical check. Each rotation is a MatMul node tagged with ``_R3``.
            Unlike ``test_r3_inserts_two_matmuls_per_block`` (synthetic spliced
            Concats on a toy decoder), this drives the genuine ``Qwen3DecoderLayer``
            attention graph through the top-level ``apply_spinquant`` API, so the
            full analyze -> validate -> find_r3_anchors -> insert path is exercised
            end-to-end against a real ``past_key_* -> Concat -> QK^T`` topology.
            Parametrized over MHA (kv_heads == attn_heads, clean K-path) and GQA
            (kv_heads < attn_heads, whose ``repeat_kv`` inserts Unsqueeze/Expand
            ops the forward walk must traverse).
        Pass criteria: exactly 2*_QWEN3_NUM_LAYERS MatMul nodes whose name
            contains ``_R3`` exist (per layer × {Q-side, K-side}).
        """
        torch.manual_seed(0)
        np.random.seed(0)
        num_kv_heads = _QWEN3_HEADS if layout == "mha" else _QWEN3_HEADS // 2
        model = _export_qwen3_causal_lm_with_kv_cache(num_kv_heads=num_kv_heads)

        apply_spinquant(model, enable_r1=False, enable_r3=True)

        n_r3_matmuls = sum(
            1 for n in model.graph.node if "_R3" in n.name and n.op_type == "MatMul"
        )
        # Pass: one Q-side + one K-side Hadamard MatMul per layer.
        assert n_r3_matmuls == 2 * _QWEN3_NUM_LAYERS

    @pytest.mark.skip_on_windows_arm64("transformers is not available on Windows ARM64")
    @pytest.mark.parametrize("layout", ["mha", "gqa"])
    def test_r3_preserves_output_qwen3(self, layout):
        """R3 must preserve the float logits of a real Qwen3 LM, MHA and GQA alike.

        Purpose: numerical counterpart to ``test_r3_inserts_two_matmuls_per_block_qwen3``.
            R3 inserts an online Hadamard H on both the Q and K paths into QK^T;
            because ``(Q@H)(K@H)^T == Q@(H@H^T)@K^T == QK^T`` the rotation cancels
            in float, so the model's logits must be unchanged. This guards that
            the splice is value-preserving on a genuine ``Qwen3DecoderLayer``
            graph — and, for GQA, that inserting R3 *upstream* of ``repeat_kv``
            (so each broadcast K head carries the same rotation as its Q group)
            still cancels.

            The comparison mirrors R3's cache convention. R3 rotates the
            *current* K before the past-key Concat, so in production the cache
            stores rotated K and ``present_key`` (rotated) is fed back as
            ``past_key`` next step. The two models therefore use *different* cache
            conventions: the original consumes un-rotated past K, the R3 model
            consumes ``past_key @ H``. Fed each in its own convention they compute
            identical attention scores. The fed values are random (not zero) so
            QK^T is non-trivial and a one-sided rotation would be caught;
            ``past_value`` carries no R3 and is identical for both.
        Pass criteria: float logits of the R3-rotated model (quantizers removed),
            fed rotated past K, match the original model's logits, fed un-rotated
            past K, within atol=1e-4.
        """
        torch.manual_seed(0)
        np.random.seed(0)
        num_kv_heads = _QWEN3_HEADS if layout == "mha" else _QWEN3_HEADS // 2
        model = _export_qwen3_causal_lm_with_kv_cache(num_kv_heads=num_kv_heads)
        token_ids = np.random.randint(0, _VOCAB, (_B, _SEQ)).astype(np.int64)

        # H rotates the per-head head_dim axis. The original model gets un-rotated
        # past K; the R3 model gets past K @ H (the rotated-cache convention R3
        # produces). past_value is shared and unrotated.
        H = hadamard_rotation_matrix(_QWEN3_HEAD_DIM)
        feeds_orig = {"input_ids": token_ids}
        feeds_r3 = {"input_ids": token_ids}
        for i in range(_QWEN3_NUM_LAYERS):
            past_key = np.random.randn(
                _B, num_kv_heads, _QWEN3_PAST_SEQ, _QWEN3_HEAD_DIM
            ).astype(np.float32)
            past_value = np.random.randn(
                _B, num_kv_heads, _QWEN3_PAST_SEQ, _QWEN3_HEAD_DIM
            ).astype(np.float32)
            feeds_orig[f"past_key_{i}"] = past_key
            feeds_r3[f"past_key_{i}"] = (past_key @ H).astype(np.float32)
            feeds_orig[f"past_value_{i}"] = past_value
            feeds_r3[f"past_value_{i}"] = past_value
        feeds_orig = _pad_dummy_input(model, **feeds_orig)
        feeds_r3 = _pad_dummy_input(model, **feeds_r3)

        y_before = _build_session(model).run(None, feeds_orig)[0]

        apply_spinquant(model, enable_r1=False, enable_r3=True)

        y_after = _build_session(model).run(None, feeds_r3)[0]
        # Pass: R3 cancels through QK^T, so logits are numerically unchanged.
        assert np.allclose(y_after, y_before, atol=1e-4)

    def test_r3_rejects_missing_past_key_inputs(self):
        """A model without past_key_* inputs must error in R3 validate.

        Purpose: R3 pins its K-side anchor to the ``past_key_* -> Concat`` site in
            the attention graph. A model exported without a KV cache has no such
            inputs, so there is nothing to anchor on — R3 must reject it up front
            (during validation) rather than silently producing a wrong rotation.
        Pass criteria: ``apply_spinquant`` raises ``ValueError`` whose message
            matches ``"R3 rotation"``.
        """
        torch.manual_seed(0)
        np.random.seed(0)
        model = _export_decoder_with_ids(LlamaStyleDecoder())  # no past_key inputs

        # Pass: validation rejects the anchor-less model with an R3-specific error.
        with pytest.raises(ValueError, match="R3 rotation"):
            apply_spinquant(model, enable_r1=False, enable_r3=True)

    @pytest.mark.parametrize("decoder_cls", _R3_DECODER_PARAMS)
    def test_r1_r2_r3_stacked_preserves_output(self, decoder_cls):
        """R1 + R2 + R3 stacked must preserve model output.

        Purpose: the three rotations act on independent axes (R1 on the residual
            hidden dim, R2 on the per-head V/o_proj dim, R3 on the Q/K head_dim
            into QK^T). Applying all three at once must still be a float no-op —
            this guards that the passes compose without interfering.
        Pass criteria: float output of the fully-rotated model (quantizers
            removed) matches the pre-rotation output within atol=1e-5.
        """
        torch.manual_seed(0)
        np.random.seed(0)
        model = _export_decoder_with_pkv(decoder_cls())
        token_ids = np.random.randint(0, _VOCAB, (_B, _SEQ)).astype(np.int64)
        y_before = _run_model(model, token_ids)

        apply_spinquant(model, enable_r1=True, enable_r2=True, enable_r3=True)

        y_after = _run_model(model, token_ids)
        # Pass: stacked rotations on independent axes leave the output unchanged.
        assert np.allclose(y_after, y_before, atol=1e-5)

    def test_r3_anchors_pinned_to_past_key_concats(self):
        """K-side anchor must be the past-key Concat for every block.

        Purpose: directly exercise ``find_r3_anchors`` (rather than the full
            ``apply_spinquant`` path) to confirm it locates, per block, the
            ``past_key_<i>`` graph input, the Concat that splices the KV cache
            onto the K path, and the downstream QK^T MatMul. Uses the synthetic
            spliced Concats from ``_export_decoder_with_pkv``.
        Pass criteria: one anchor per block, and for block ``i`` the anchor's
            ``past_key_input_name == "past_key_{i}"``, its ``k_concat_node`` is a
            Concat, and its ``qk_matmul_node`` is a MatMul.
        """
        from aimet_onnx.spinquant.model_analysis import (
            find_r3_anchors,
        )

        torch.manual_seed(0)
        np.random.seed(0)
        model = _export_decoder_with_pkv(LlamaStyleDecoder())

        ir_model = to_ir(model)
        role_map = analyze_on_ir(model, ir_model)
        anchors = find_r3_anchors(role_map, ir_model)

        # Pass: exactly one anchor per block, each pinned to that block's
        # past_key input / Concat / QK^T MatMul.
        assert len(anchors) == len(role_map.blocks)
        for i, anchor in enumerate(anchors):
            assert anchor.past_key_input_name == f"past_key_{i}"
            assert len(anchor.k_consumers) == 1
            assert anchor.k_consumers[0].op_type == "Concat"
            assert len(anchor.qk_matmul_nodes) == 1
            assert anchor.qk_matmul_nodes[0].op_type == "MatMul"


# Tiny Qwen3 shape used by the find_r3_anchors tests below. These are NOT the
# real Qwen3-0.6B dims — they're the smallest config that still exports the
# genuine ``past_key_* -> Concat -> QK^T`` attention topology cheaply.
_QWEN3_HIDDEN = 32
_QWEN3_HEADS = 4
_QWEN3_HEAD_DIM = 8
_QWEN3_INTERMEDIATE = 64
_QWEN3_NUM_LAYERS = 2
_QWEN3_PAST_SEQ = 3


def _export_qwen3_layers_with_kv_cache(num_kv_heads: int) -> onnx.ModelProto:
    """Export real ``Qwen3DecoderLayer`` stack with a KV cache to ONNX.

    Instantiates ``_QWEN3_NUM_LAYERS`` genuine ``Qwen3DecoderLayer`` modules
    (random weights — no checkpoint download) and traces them with a
    ``DynamicCache`` primed by ``past_key_*`` / ``past_value_*`` inputs. Tracing
    through ``Cache.update`` is what makes torch emit the real
    ``past_key_<i> -> Concat -> QK^T MatMul`` topology that ``find_r3_anchors``
    pins on, instead of the synthetic Concats other R3 tests splice in.

    ``num_kv_heads`` toggles attention layout: equal to ``_QWEN3_HEADS`` gives
    MHA (``repeat_kv`` is a no-op, clean K-path); smaller gives GQA, whose
    ``repeat_kv`` expansion inserts Unsqueeze/Expand/Reshape ops on the K-path.

    transformers is imported lazily so this module still collects where it is
    unavailable (e.g. Windows ARM64).
    """
    from transformers.models.qwen3.modeling_qwen3 import (
        Qwen3Config,
        Qwen3DecoderLayer,
        Qwen3RotaryEmbedding,
    )
    from transformers.cache_utils import DynamicCache

    cfg = Qwen3Config(
        hidden_size=_QWEN3_HIDDEN,
        num_attention_heads=_QWEN3_HEADS,
        num_key_value_heads=num_kv_heads,
        head_dim=_QWEN3_HEAD_DIM,
        intermediate_size=_QWEN3_INTERMEDIATE,
        num_hidden_layers=_QWEN3_NUM_LAYERS,
        vocab_size=64,
        max_position_embeddings=64,
        _attn_implementation="eager",
    )
    layers = nn.ModuleList(
        [Qwen3DecoderLayer(cfg, layer_idx=i).eval() for i in range(_QWEN3_NUM_LAYERS)]
    )
    rotary = Qwen3RotaryEmbedding(cfg)

    seq, past = _SEQ, _QWEN3_PAST_SEQ
    hidden = torch.randn(_B, seq, _QWEN3_HIDDEN)
    position_ids = torch.arange(past, past + seq).unsqueeze(0)
    cos, sin = rotary(hidden, position_ids)
    cache_position = torch.arange(past, past + seq)
    past_kv = [
        torch.randn(_B, num_kv_heads, past, _QWEN3_HEAD_DIM)
        for _ in range(2 * _QWEN3_NUM_LAYERS)
    ]

    class _Wrapper(nn.Module):
        def __init__(self, layers):
            super().__init__()
            self.layers = layers

        def forward(self, hidden, cos, sin, *past_kv):
            cache = DynamicCache()
            for i in range(_QWEN3_NUM_LAYERS):
                cache.update(past_kv[2 * i], past_kv[2 * i + 1], i)
            x = hidden
            for layer in self.layers:
                x = layer(
                    x,
                    position_embeddings=(cos, sin),
                    past_key_values=cache,
                    use_cache=True,
                    cache_position=cache_position,
                )
            return x

    input_names = ["hidden", "cos", "sin"]
    for i in range(_QWEN3_NUM_LAYERS):
        input_names += [f"past_key_{i}", f"past_value_{i}"]

    buf = io.BytesIO()
    torch.onnx.export(
        _Wrapper(layers).eval(),
        (hidden, cos, sin, *past_kv),
        buf,
        input_names=input_names,
        output_names=["out"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    buf.seek(0)
    return load_model(buf)


def _cache_keys(cache, layer_idx):
    """Read layer ``layer_idx``'s updated keys from a DynamicCache, version-robustly.

    transformers >= 5 stores per-layer tensors under ``cache.layers[i].keys``;
    older versions use the ``cache.key_cache[i]`` list.
    """
    if hasattr(cache, "layers"):
        return cache.layers[layer_idx].keys
    return cache.key_cache[layer_idx]


def _cache_values(cache, layer_idx):
    """Read layer ``layer_idx``'s updated values from a DynamicCache (see ``_cache_keys``)."""
    if hasattr(cache, "layers"):
        return cache.layers[layer_idx].values
    return cache.value_cache[layer_idx]


def _export_qwen3_causal_lm_with_kv_cache(
    num_kv_heads: int = _QWEN3_HEADS,
) -> onnx.ModelProto:
    """Export a full real-Qwen3 causal LM (embed -> layers -> norm -> lm_head) with a KV cache.

    ``num_kv_heads`` toggles attention layout: equal to ``_QWEN3_HEADS`` (the
    default) gives MHA, where ``repeat_kv`` is a no-op and the K-path is clean;
    a smaller value gives GQA, whose ``repeat_kv`` expansion inserts
    Unsqueeze/Expand/Reshape ops on the K-path between the past-key Concat and
    QK^T.

    Wraps a genuine ``Qwen3DecoderLayer`` stack with the prologue/epilogue that
    ``apply_spinquant`` needs to run end-to-end: a ``Gather`` embed_tokens, a
    final ``RMSNorm``, and an ``lm_head`` MatMul. With those present,
    ``get_decoder_block_boundaries`` / ``get_llm_topology`` detect 2 blocks,
    and the export still emits the genuine ``past_key_<i> -> Concat -> QK^T``
    topology ``find_r3_anchors`` pins on — so the top-level ``apply_spinquant``
    R3 path can be exercised against a real attention graph rather than the
    synthetic Concats spliced in by ``_export_decoder_with_pkv``.

    Two details make block detection work on this tiny export:

    * cos/sin are computed *inside* the graph from the embedded tokens (as a
      real causal-LM forward does). Feeding ``position_ids`` and letting the
      first layer build the K cache from a graph-input rotary instead degenerates
      layer 0's past-key Concat into a single-input Concat that R3 can't anchor.
    * Every RMSNorm gamma is randomized. Qwen3 initializes all gammas to ones,
      so the export/folding dedupes the identical initializers and only the first
      norm keeps a distinct (detectable) scale — randomizing keeps all of them
      distinct so ``find_active_norms`` sees every block's norms.

    transformers is imported lazily so this module still collects where it is
    unavailable (e.g. Windows ARM64).
    """
    from transformers.models.qwen3.modeling_qwen3 import (
        Qwen3Config,
        Qwen3DecoderLayer,
        Qwen3RMSNorm,
        Qwen3RotaryEmbedding,
    )
    from transformers.cache_utils import DynamicCache

    cfg = Qwen3Config(
        hidden_size=_QWEN3_HIDDEN,
        num_attention_heads=_QWEN3_HEADS,
        num_key_value_heads=num_kv_heads,
        head_dim=_QWEN3_HEAD_DIM,
        intermediate_size=_QWEN3_INTERMEDIATE,
        num_hidden_layers=_QWEN3_NUM_LAYERS,
        vocab_size=_VOCAB,
        max_position_embeddings=64,
        _attn_implementation="eager",
    )

    class _CausalLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = nn.Embedding(_VOCAB, _QWEN3_HIDDEN)
            self.layers = nn.ModuleList(
                [
                    Qwen3DecoderLayer(cfg, layer_idx=i).eval()
                    for i in range(_QWEN3_NUM_LAYERS)
                ]
            )
            self.norm = Qwen3RMSNorm(_QWEN3_HIDDEN)
            self.lm_head = nn.Linear(_QWEN3_HIDDEN, _VOCAB, bias=False)
            self.rotary = Qwen3RotaryEmbedding(cfg)
            # Randomize every RMSNorm gamma so the (otherwise all-ones, hence
            # deduped) scale initializers stay distinct and detectable.
            for module in (*self.layers, self.norm):
                for name, param in module.named_parameters():
                    if "norm" in name.lower():
                        with torch.no_grad():
                            param.copy_(torch.randn_like(param))

        def forward(self, token_ids, *past_kv):
            seq, past = _SEQ, _QWEN3_PAST_SEQ
            position_ids = torch.arange(past, past + seq).unsqueeze(0)
            cache_position = torch.arange(past, past + seq)
            x = self.embed_tokens(token_ids)
            cos, sin = self.rotary(x, position_ids)
            cache = DynamicCache()
            for i in range(_QWEN3_NUM_LAYERS):
                cache.update(past_kv[2 * i], past_kv[2 * i + 1], i)
            for layer in self.layers:
                x = layer(
                    x,
                    position_embeddings=(cos, sin),
                    past_key_values=cache,
                    use_cache=True,
                    cache_position=cache_position,
                )
            logits = self.lm_head(self.norm(x))
            # Surface the updated ("present") KV so the exporter emits past-KV
            # *outputs* to match the past-KV inputs. The cache is mutated in
            # place inside each attention block; unless its tensors are part of
            # the returned values, torch.onnx.export traces only logits and the
            # present_key_*/present_value_* Concats stay buried as intermediates.
            present = []
            for i in range(_QWEN3_NUM_LAYERS):
                present += [_cache_keys(cache, i), _cache_values(cache, i)]
            return (logits, *present)

    token_ids = torch.randint(0, _VOCAB, (_B, _SEQ))
    past_kv = [
        torch.randn(_B, num_kv_heads, _QWEN3_PAST_SEQ, _QWEN3_HEAD_DIM)
        for _ in range(2 * _QWEN3_NUM_LAYERS)
    ]

    input_names = ["input_ids"]
    output_names = ["logits"]
    for i in range(_QWEN3_NUM_LAYERS):
        input_names += [f"past_key_{i}", f"past_value_{i}"]
        output_names += [f"present_key_{i}", f"present_value_{i}"]

    buf = io.BytesIO()
    torch.onnx.export(
        _CausalLM().eval(),
        (token_ids, *past_kv),
        buf,
        input_names=input_names,
        output_names=output_names,
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    buf.seek(0)
    return load_model(buf)


class TestFindR3Anchors:
    """Unit tests for find_r3_anchors against a real Qwen3 attention graph.

    find_r3_anchors only reads ``role_map.blocks`` (for the count) and
    ``role_map.past_key_input_names`` (collected at role-map build time), so
    these tests pass a lightweight stub with the right block count and past_key
    names and exercise the anchor-finding logic purely against the exported
    ONNX graph.
    """

    @pytest.mark.skip_on_windows_arm64("transformers is not available on Windows ARM64")
    def test_find_r3_anchors_mha(self):
        """MHA Qwen3 (kv_heads == attn_heads): one anchor per block on past_key_*.

        Purpose: validate ``find_r3_anchors`` against a genuine ``Qwen3DecoderLayer``
            attention graph (traced through a DynamicCache) in MHA layout, where
            ``repeat_kv`` is a no-op and the K-path from past_key to QK^T is clean.
            This is the realistic topology the synthetic-Concat tests approximate.
        Pass criteria: one anchor per layer; for layer ``i`` the anchor pins
            ``past_key_{i}`` with a Concat ``k_concat_node`` and a MatMul
            ``qk_matmul_node``, and the Q-side and K-side feed *different* inputs
            of that MatMul (``q_consumer_input_idx != k_consumer_input_idx``).
        """
        import types

        torch.manual_seed(0)
        model = _export_qwen3_layers_with_kv_cache(num_kv_heads=_QWEN3_HEADS)

        role_map = types.SimpleNamespace(
            blocks=[None] * _QWEN3_NUM_LAYERS,
            past_key_input_names=[
                inp.name for inp in model.graph.input if "past_key" in inp.name
            ],
        )
        ir_model = to_ir(model)
        anchors = find_r3_anchors(role_map, ir_model)

        # Pass: anchors found for every layer, correctly identifying past_key
        # input, Concat, QK^T MatMul, and distinct Q/K operand positions.
        assert len(anchors) == _QWEN3_NUM_LAYERS
        for i, anchor in enumerate(anchors):
            assert anchor.past_key_input_name == f"past_key_{i}"
            assert len(anchor.k_consumers) == 1
            assert anchor.k_consumers[0].op_type == "Concat"
            assert len(anchor.qk_matmul_nodes) == 1
            assert anchor.qk_matmul_nodes[0].op_type == "MatMul"
            # Q-side and K-side must be distinct inputs of the QK^T MatMul.
            assert anchor.q_input_values[0] is not anchor.k_consumers[0].outputs[0]

    @pytest.mark.skip_on_windows_arm64("transformers is not available on Windows ARM64")
    def test_find_r3_anchors_gqa(self):
        """GQA Qwen3 (kv_heads < attn_heads): one anchor per block through repeat_kv.

        Purpose: validate ``find_r3_anchors`` against a GQA ``Qwen3DecoderLayer``
            attention graph. When kv_heads < attn_heads, ``repeat_kv`` inserts a
            clean ``Unsqueeze -> Expand -> Reshape`` chain between the past_key
            Concat and QK^T to broadcast each KV head across its query-head group.
            The forward walk now traverses those ops, so anchor finding resolves
            the same per-block ``past_key_* -> Concat -> QK^T`` topology as MHA.
        Pass criteria: one anchor per layer; for layer ``i`` the anchor pins
            ``past_key_{i}`` with a Concat ``k_concat_node`` and a MatMul
            ``qk_matmul_node``, and the Q-side and K-side feed *different* inputs
            of that MatMul (``q_consumer_input_idx != k_consumer_input_idx``).
        """
        import types

        torch.manual_seed(0)
        model = _export_qwen3_layers_with_kv_cache(num_kv_heads=_QWEN3_HEADS // 2)

        role_map = types.SimpleNamespace(
            blocks=[None] * _QWEN3_NUM_LAYERS,
            past_key_input_names=[
                inp.name for inp in model.graph.input if "past_key" in inp.name
            ],
        )
        ir_model = to_ir(model)
        anchors = find_r3_anchors(role_map, ir_model)

        assert len(anchors) == _QWEN3_NUM_LAYERS
        for i, anchor in enumerate(anchors):
            assert anchor.past_key_input_name == f"past_key_{i}"
            assert len(anchor.k_consumers) == 1
            assert anchor.k_consumers[0].op_type == "Concat"
            assert len(anchor.qk_matmul_nodes) == 1
            assert anchor.qk_matmul_nodes[0].op_type == "MatMul"
            # Q-side and K-side must be distinct inputs of the QK^T MatMul.
            assert anchor.q_input_values[0] is not anchor.k_consumers[0].outputs[0]


class TestApplySpinquant:
    """End-to-end tests for apply_spinquant"""

    @pytest.mark.parametrize(
        "decoder_cls",
        [LlamaStyleDecoder, Qwen3StyleDecoder, Phi3StyleDecoder],
    )
    def test_float_output_preserved(self, decoder_cls):
        """apply_spinquant must preserve model output numrically."""
        torch.manual_seed(0)
        np.random.seed(0)
        model = _export_decoder_with_ids(decoder_cls())
        token_ids = np.random.randint(0, _VOCAB, (_B, _SEQ)).astype(np.int64)

        y_before = _run_model(model, token_ids)

        """
        When: apply_spinquant correctly applied R1 rotation
        Then: The rotated model is mathematically equivalent to original FP32 model.
        """

        apply_spinquant(model)

        y_after = _run_model(model, token_ids)
        assert np.allclose(y_before, y_after, atol=1e-5)

    @pytest.mark.parametrize(
        "decoder_cls",
        [LlamaStyleDecoder, Qwen3StyleDecoder, Phi3StyleDecoder],
    )
    def test_weights_changed(self, decoder_cls):
        """apply_spinquant must modify weight initializers in the model."""
        torch.manual_seed(0)
        np.random.seed(0)
        model = _export_decoder_with_ids(decoder_cls())

        # Find the embed_tokens initializer (Gather weight: shape [_VOCAB, _H]).
        embed_name = next(
            init.name
            for init in model.graph.initializer
            if numpy_helper.to_array(init).shape == (_VOCAB, _H)
        )
        w_before = numpy_helper.to_array(
            ParamUtils.get_param_by_name(model, embed_name)
        ).copy()

        apply_spinquant(model)

        w_after = numpy_helper.to_array(ParamUtils.get_param_by_name(model, embed_name))
        assert not np.array_equal(w_before, w_after)

    @staticmethod
    def _export_tied_decoder(decoder_cls):
        """
        Export decoder_cls with lm_head tied to embed_tokens and a nonuniform final norm.

        Constant folding is disabled: it would fold lm_head's Transpose into a separate
        initializer and so untie the weights by itself.
        """
        torch.manual_seed(0)
        decoder = decoder_cls()
        decoder.lm_head.weight = decoder.embed_tokens.weight
        with torch.no_grad():
            decoder.norm.weight.copy_(torch.linspace(0.5, 2.0, _H))
        token_ids = torch.randint(0, _VOCAB, (_B, _SEQ))
        model = _attach_past_value_input(
            _export_to_onnx(decoder, token_ids, do_constant_folding=False)
        )

        roles = analyze_on_ir(model, to_ir(model))
        lm_head_weight, _ = _get_weight_value(roles.lm_head[0])
        assert lm_head_weight is roles.embed_tokens[0].inputs[0], (
            "test setup: expected lm_head and embed_tokens to share one initializer"
        )
        return model, token_ids.numpy()

    @pytest.mark.parametrize(
        "decoder_cls",
        [LlamaStyleDecoder, Qwen3StyleDecoder, Phi3StyleDecoder],
    )
    def test_r1_raises_on_tied_lm_head(self, decoder_cls):
        """
        Given: A decoder whose lm_head and embed_tokens share one initializer (tied weights)
        When: apply_spinquant is called
        Then: It raises an error pointing to duplicate_shared_initializers, and leaves the
              model unchanged
        """
        model, _ = self._export_tied_decoder(decoder_cls)
        original = onnx.ModelProto()
        original.CopyFrom(model)

        with pytest.raises(RuntimeError, match="duplicate_shared_initializers"):
            apply_spinquant(model)

        assert model == original

    @pytest.mark.parametrize(
        "decoder_cls",
        [LlamaStyleDecoder, Qwen3StyleDecoder, Phi3StyleDecoder],
    )
    def test_r1_preserves_output_after_untying_lm_head(self, decoder_cls):
        """
        Given: A decoder with tied lm_head/embed_tokens, untied with
               duplicate_shared_initializers as the error message recommends
        When: apply_spinquant is called
        Then: Output is preserved
        """
        model, token_ids = self._export_tied_decoder(decoder_cls)
        assert duplicate_shared_initializers(model.graph) > 0

        y_before = _run_model(model, token_ids)
        apply_spinquant(model)
        onnx.checker.check_model(model)

        assert np.allclose(_run_model(model, token_ids), y_before, atol=1e-5)

    def test_r1_preserves_output_with_no_final_norm(self):
        """Model with no final norm layer should still work"""
        torch.manual_seed(0)
        np.random.seed(0)

        class _OddNormDecoder(nn.Module):
            """1 block + embed_tokens + lm_head, no final norm → 2 active norms."""

            def __init__(self):
                super().__init__()
                self.embed_tokens = nn.Embedding(_VOCAB, _H)
                self.block0 = _LlamaBlock()
                self.lm_head = nn.Linear(_H, _VOCAB, bias=False)

            def forward(self, token_ids):
                return self.lm_head(self.block0(self.embed_tokens(token_ids)))

        model = _export_decoder_with_ids(_OddNormDecoder())
        token_ids = np.random.randint(0, _VOCAB, (_B, _SEQ)).astype(np.int64)
        y_before = _run_model(model, token_ids)

        """
        When: apply_spinquant is called on a backbone with no trailing final norm.
        Then: output is preserved, un-rotated by an online rotation on the residual.
        """
        apply_spinquant(model, enable_r1=True)

        assert np.allclose(_run_model(model, token_ids), y_before, atol=1e-5)

    def test_r1_preserves_output_with_projection_before_final_norm(self):
        """
        Given:
            Final Residual --> Linear --> RMSNorm --> Output
        """
        torch.manual_seed(0)
        np.random.seed(0)

        class _FinalProjectionDecoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed_tokens = nn.Embedding(_VOCAB, _H)
                self.block0 = _LlamaBlock()
                self.out_proj = nn.Linear(_H, _H, bias=False)
                self.norm = RMSNorm(_H)

            def forward(self, token_ids):
                x = self.block0(self.embed_tokens(token_ids))
                return self.norm(self.out_proj(x))

        model = _export_decoder_with_ids(_FinalProjectionDecoder())
        token_ids = np.random.randint(0, _VOCAB, (_B, _SEQ)).astype(np.int64)
        y_before = _run_model(model, token_ids)

        """
        When: apply_spinquant is called on a backbone whose last residual add is
              followed by a projection.
        Then: The final model output is preserved.
        """
        apply_spinquant(model, enable_r1=True)

        assert np.allclose(_run_model(model, token_ids), y_before, atol=1e-5)

    @pytest.mark.skip_on_windows_arm64("transformers is not available on Windows ARM64")
    def test_r1_preserves_output_predicated_moe(self, add_genai_tests_path):
        """
        Given: A Qwen3-MoE exported as GenAI Lab exports it, one If per expert,
               with every expert's branch forced to run
        When: Apply R1 with the model's topology
        Then: The output is unchanged, so every expert absorbed the rotation on its
              input and on its output
        """
        model, cfg, inputs = export_predicated_moe(selection="all")
        feeds = dict(
            zip(
                ("input_ids", "position_ids", "attention_mask"),
                (t.numpy() for t in inputs),
            )
        )
        y_before = _build_session(model).run(None, feeds)[0]

        apply_spinquant(
            model, enable_r1=True, topology=analyze_llm_topology(model, cfg.model_type)
        )

        y_after = _build_session(model).run(None, feeds)[0]
        assert np.allclose(y_after, y_before, atol=1e-5)

    def test_embedding_weight_rotated(self):
        """External embedding.pth weight (raw tensor) must be rotated by R_L after apply_spinquant."""
        torch.manual_seed(0)

        backbone_model = _export_vlm_backbone(VLMBackbone())

        # Simulate torch.load("embedding.pth") → raw tensor [vocab, hidden]
        embedding = torch.randn(_VOCAB, _H)
        W_before = embedding.clone()

        """
        When: apply_spinquant is called with an external embedding tensor.
        Then: tensor is modified in-place (rotated by R_L).
        """
        apply_spinquant(backbone_model, embedding=embedding)

        assert not torch.equal(embedding, W_before)

    def test_embedding_rotation_consistent_with_backbone(self):
        """Backbone(embedding_rotated[i]) == backbone_rotated(embedding_orig[i])."""
        torch.manual_seed(0)
        np.random.seed(0)

        backbone_model = _export_vlm_backbone(VLMBackbone())

        embedding = torch.randn(_VOCAB, _H)
        W_orig = embedding.clone().numpy()  # [vocab, H]

        # Baseline: original backbone on original embedding rows
        y_before = _run_model(backbone_model, W_orig[:_SEQ].reshape(1, _SEQ, _H))

        apply_spinquant(backbone_model, embedding=embedding)

        W_rot = embedding.numpy()  # rotated in-place by R_L

        """
        When: backbone_rotated receives embedding_rotated rows as inputs_embeds.
        Then: output matches baseline (original backbone on original embedding).
        """
        y_after = _run_model(backbone_model, W_rot[:_SEQ].reshape(1, _SEQ, _H))
        assert np.allclose(y_before, y_after, atol=1e-5)

    def test_visual_output_rotated_by_r_l(self):
        """Visual encoder output must equal y_before @ R_L after apply_spinquant."""
        torch.manual_seed(0)
        np.random.seed(0)

        backbone_model = _export_vlm_backbone(VLMBackbone())
        visual_model = _export_vit(ViTEncoder())

        x_vit = np.random.randn(_VIT_N, _VIT_D).astype(np.float32)

        y_vit_before = _run_model(visual_model, x_vit)

        """
        When: apply_spinquant is called with backbone and visual models.
        Then: visual encoder output equals y_before @ R_L.
        """
        embedding = torch.randn(_VOCAB, _H)
        apply_spinquant(backbone_model, visual_model=visual_model, embedding=embedding)

        R_L = (get_hadamard_matrix(_VIT_D_L) / np.sqrt(_VIT_D_L)).astype(np.float32)

        y_vit_after = _run_model(visual_model, x_vit)
        assert np.allclose(y_vit_after, y_vit_before @ R_L)

    def test_visual_output_rotated_for_in_graph_embedding(self):
        """
        An internal embed_tokens absorbs R1 offline, so the visual encoder must
        be rotated offline too rather than online.
        """
        torch.manual_seed(0)
        np.random.seed(0)

        model = _export_decoder_with_ids(LlamaStyleDecoder())
        visual_model = _export_vit(ViTEncoder())

        x_vit = np.random.randn(_VIT_N, _VIT_D).astype(np.float32)
        token_ids = np.random.randint(0, _VOCAB, (_B, _SEQ)).astype(np.int64)

        y_vit_before = _run_model(visual_model, x_vit)
        y_before = _run_model(model, token_ids)

        """
        When: apply_spinquant is called with a visual model and in-graph embed_tokens.
        Then: merger_linear2 is rotated offline and the backbone inserts no online
              rotation; backbone output is preserved.
        """
        apply_spinquant(model, visual_model=visual_model)

        R_L = (get_hadamard_matrix(_VIT_D_L) / np.sqrt(_VIT_D_L)).astype(np.float32)
        assert np.allclose(_run_model(visual_model, x_vit), y_vit_before @ R_L)
        assert not any(is_online_rotation_op(node) for node in to_ir(model).graph)
        assert np.allclose(_run_model(model, token_ids), y_before, atol=1e-5)

    @pytest.mark.parametrize("pass_embedding", [True, False])
    def test_vlm_end_to_end_preserved(self, pass_embedding):
        """
        R1 must preserve the output of a VLM prompt: token embeddings read from the
        embedding table concatenated with the visual encoder's projected output,
        the way the host builds inputs_embeds.
        """
        torch.manual_seed(0)
        np.random.seed(0)

        backbone_model = _export_vlm_backbone(VLMBackbone())
        visual_model = _export_vit(ViTEncoder())
        embedding = torch.randn(_VOCAB, _H)
        x_vit = np.random.randn(_VIT_N, _VIT_D).astype(np.float32)

        def run_prompt():
            visual_embeds = _run_model(visual_model, x_vit)
            token_embeds = embedding.numpy()[: _SEQ - len(visual_embeds)]
            inputs_embeds = np.concatenate([token_embeds, visual_embeds])
            return _run_model(backbone_model, inputs_embeds.reshape(1, _SEQ, _H))

        y_before = run_prompt()

        """
        When: apply_spinquant is called with a visual model, with or without an
              external embedding.
        Then: the prompt reproduces its pre-rotation output, and R1 is absorbed
              offline whenever an embedding was there to absorb it.
        """
        kwargs = {"embedding": embedding} if pass_embedding else {}
        apply_spinquant(backbone_model, visual_model=visual_model, **kwargs)

        assert np.allclose(run_prompt(), y_before, atol=1e-5)
        online = any(
            is_online_rotation_op(node) for node in to_ir(backbone_model).graph
        )
        assert online == (not pass_embedding)

    @pytest.mark.skip_on_windows_arm64("transformers is not available on Windows ARM64")
    @pytest.mark.parametrize(
        "with_lm_head",
        [True, False],
    )
    @pytest.mark.parametrize("hidden_size", [1024, 1536])
    @pytest.mark.parametrize("with_embedding", [True, False])
    def test_r1_preserves_output_for_headless_model(
        self, with_lm_head, with_embedding, hidden_size
    ):
        """
        R1 must preserve the output of a real Qwen3 export with or without
        lm_head / embed_tokens.
        """
        torch.manual_seed(0)
        np.random.seed(0)
        model = qwen3_causal_lm(
            with_lm_head=with_lm_head,
            with_embedding=with_embedding,
            hidden_size=hidden_size,
            **_QWEN3_SMALL,
        )
        output_name = model.graph.output[0].name

        named_inputs = {}
        if not with_embedding:
            # Zero-filled embeddings would flow through the graph as zeros, making the
            # comparison vacuous.
            named_inputs["inputs_embeds"] = np.random.randn(1, 8, hidden_size).astype(
                np.float32
            )
        dummy_input = _pad_dummy_input(model, **named_inputs)

        y_before = _build_session(model).run([output_name], dummy_input)[0]

        apply_spinquant(model, enable_r1=True)

        y_after = _build_session(model).run([output_name], dummy_input)[0]
        assert np.allclose(y_before, y_after, atol=1e-4)

        # No embed_tokens weight to absorb R1 -> embeddings rotated online.
        # Matched by name: a headless export also rotates the final residual.
        embedding_rotations = [
            node
            for node in to_ir(model).graph
            if is_online_rotation_op(node) and "inputs_embeds" in node.name
        ]
        assert bool(embedding_rotations) == (not with_embedding)

    @pytest.mark.skip_on_windows_arm64("transformers is not available on Windows ARM64")
    @pytest.mark.parametrize("with_lm_head", [True, False])
    def test_r1_rotates_external_embedding(self, with_lm_head):
        """
        R1 on a backbone taking inputs_embeds must rotate the externally supplied
        embedding so backbone_rotated(embedding_rotated) matches the original output.
        """
        torch.manual_seed(0)
        np.random.seed(0)
        hidden_size, seq_len = 1024, 8
        model = qwen3_causal_lm(
            seq_len=seq_len,
            with_lm_head=with_lm_head,
            with_embedding=False,
            hidden_size=hidden_size,
            **_QWEN3_SMALL,
        )
        output_name = model.graph.output[0].name

        # Simulate torch.load("embedding.pth") → raw tensor [vocab, hidden]
        embedding = torch.randn(_VOCAB, hidden_size)
        rows_before = (
            embedding.numpy().copy()[:seq_len].reshape(1, seq_len, hidden_size)
        )

        y_before = _build_session(model).run(
            [output_name], _pad_dummy_input(model, inputs_embeds=rows_before)
        )[0]

        apply_spinquant(model, enable_r1=True, embedding=embedding)

        # Rotation lands on the caller's tensor, not in the graph.
        rows_after = embedding.numpy()[:seq_len].reshape(1, seq_len, hidden_size)
        assert not np.array_equal(rows_before, rows_after)

        y_after = _build_session(model).run(
            [output_name], _pad_dummy_input(model, inputs_embeds=rows_after)
        )[0]
        assert np.allclose(y_before, y_after, atol=1e-4)

    @pytest.mark.parametrize("dynamo", [True, False])
    def test_spinquant_r2_sha_gqa(self, dynamo):
        """R2 on a SHA + GQA decoder must preserve output (rotated-cache)"""
        torch.manual_seed(0)
        np.random.seed(0)
        head_dim, num_kv, group, num_layers = 8, 2, 2, 2
        seq, past = 4, 3
        model = transformer_blocks.sha_gqa_decoder(
            head_dim=head_dim,
            num_kv=num_kv,
            group=group,
            vocab=_VOCAB,
            num_layers=num_layers,
            seq=seq,
            past=past,
            dynamo=dynamo,
        )
        if dynamo:
            fix_node_names_pass(model)

        # Make dummy input
        input_dict = make_dummy_input(model)
        input_dict["input_ids"] = np.random.randint(0, _VOCAB, (1, seq)).astype(
            np.int64
        )
        input_dict["attention_mask"] = np.zeros_like(input_dict["attention_mask"])

        y_before = _build_session(model).run(None, input_dict)

        apply_spinquant(model, enable_r2=True)
        # After R2, expects V-Cache inputs to be rotated
        # Rotate value cache from dummy input
        H = hadamard_rotation_matrix(head_dim).astype(np.float32)

        def _rotate_cache(tensor):
            return (tensor @ H).astype(np.float32)

        input_dict_r2 = dict(input_dict)
        for name, tensor in input_dict.items():
            if name.startswith("past_value_"):
                input_dict_r2[name] = _rotate_cache(tensor)

        y_after = _build_session(model).run(None, input_dict_r2)
        # Logits match
        assert np.allclose(y_before[0], y_after[0], atol=1e-4, rtol=1e-4)
        # Key cache matches
        for key_before, key_after in zip(y_before[1::2], y_after[1::2]):
            assert np.allclose(key_before, key_after, atol=1e-4, rtol=1e-4)
        # Value cache is rotated
        for value_before, value_after in zip(y_before[2::2], y_after[2::2]):
            assert np.allclose(
                _rotate_cache(value_before), value_after, atol=1e-4, rtol=1e-4
            )

    @pytest.mark.parametrize("rescale_key_tensor", [True, False])
    def test_spinquant_r3_sha_gqa(self, rescale_key_tensor):
        """R3 on a SHA + GQA decoder must preserve output (rotated-cache)"""
        torch.manual_seed(0)
        np.random.seed(0)
        head_dim, num_kv, group, num_layers = 8, 2, 2, 2
        seq, past = 4, 3
        model = transformer_blocks.sha_gqa_decoder(
            head_dim=head_dim,
            num_kv=num_kv,
            group=group,
            vocab=_VOCAB,
            num_layers=num_layers,
            seq=seq,
            past=past,
            dynamo=True,
            rescale_key_tensor=rescale_key_tensor,
        )

        # Make dummy input
        input_dict = make_dummy_input(model)
        input_dict["input_ids"] = np.random.randint(0, _VOCAB, (1, seq)).astype(
            np.int64
        )
        input_dict["attention_mask"] = np.zeros_like(input_dict["attention_mask"])

        y_before = _build_session(model).run(None, input_dict)

        apply_spinquant(model, enable_r3=True)

        r3_matmuls = [
            n for n in model.graph.node if "_R3" in n.name and n.op_type == "MatMul"
        ]
        for n in r3_matmuls:
            assert is_online_rotation_op(SimpleNamespace(type=n.op_type, name=n.name))
        assert len(r3_matmuls) == num_layers * (num_kv + group * num_kv)
        # no name collisions
        assert len({n.name for n in r3_matmuls}) == len(r3_matmuls)

        # After R3, expects K-Cache inputs to be rotated
        # Rotate key cache from dummy input
        H = hadamard_rotation_matrix(head_dim).astype(np.float32)

        def _rotate_cache(tensor):
            return np.swapaxes(np.swapaxes(tensor, -1, -2) @ H, -1, -2).astype(
                np.float32
            )

        input_dict_r3 = dict(input_dict)
        for name, tensor in input_dict.items():
            if name.startswith("past_key_"):
                input_dict_r3[name] = _rotate_cache(tensor)

        y_after = _build_session(model).run(None, input_dict_r3)
        # Logits match
        assert np.allclose(y_before[0], y_after[0], atol=1e-4, rtol=1e-4)
        # Key cache is rotated
        for key_before, key_after in zip(y_before[1::2], y_after[1::2]):
            assert np.allclose(
                _rotate_cache(key_before), key_after, atol=1e-4, rtol=1e-4
            )
        # Value cache matches
        for value_before, value_after in zip(y_before[2::2], y_after[2::2]):
            assert np.allclose(value_before, value_after, atol=1e-4, rtol=1e-4)

    def test_post_writing_norm_raises_and_leaves_model_untouched(self):
        """apply_spinquant must raise ValueError for Gemma-style architectures (post-writing norms)
        and must not modify any initializers before raising."""
        torch.manual_seed(0)
        model = _export_decoder_with_ids(Gemma3StyleDecoder())

        init_before = {
            t.name: numpy_helper.to_array(t).copy() for t in model.graph.initializer
        }

        """
        When: apply_spinquant is applied for Gemma3/Gemma4 style architectures.
        Then: Must raise ValueError and initializers are not modified.
        """

        with pytest.raises(ValueError):
            apply_spinquant(model)

        for name, arr_before in init_before.items():
            arr_after = numpy_helper.to_array(ParamUtils.get_param_by_name(model, name))
            assert np.array_equal(arr_before, arr_after)


class TestLowPrecisionGraphs:
    """SpinQuant on float16 / bfloat16 graphs."""

    @pytest.mark.parametrize(
        "elem_type", [onnx.TensorProto.FLOAT16, onnx.TensorProto.BFLOAT16]
    )
    def test_online_hadamard_matches_untyped_tensor_dtype(self, elem_type):
        """
        Given: A low-precision graph whose intermediate tensors carry no type, as in
               a torch export
        When: Insert an online Hadamard on an intermediate tensor
        Then: The Hadamard takes the tensor's dtype, inferred from the graph, and the
              model leaves the tensor's own type unset
        """
        x = onnx.helper.make_tensor_value_info("x", elem_type, [1, 4])
        y = onnx.helper.make_tensor_value_info("y", elem_type, [1, 4])
        graph = onnx.helper.make_graph(
            [
                onnx.helper.make_node("Relu", ["x"], ["hidden"], name="relu"),
                onnx.helper.make_node("Neg", ["hidden"], ["y"], name="neg"),
            ],
            "g",
            [x],
            [y],
        )
        ir_model = onnx_ir.from_proto(onnx.helper.make_model(graph))
        hidden = onnx_ir.convenience.create_value_mapping(ir_model.graph)["hidden"]
        assert hidden.dtype is None

        rotated, node = insert_online_hadamard_node(
            ir_model,
            target_value=hidden,
            consumer_nodes=list(hidden.consumers()),
            H=hadamard_rotation_matrix(4),
            name_prefix="spinquant_hidden_R1",
            value_dtypes=infer_value_dtypes(ir_model),
        )

        expected = onnx_ir.DataType(elem_type)
        assert node.inputs[1].const_value.dtype == expected
        assert rotated.dtype == expected
        assert hidden.dtype is None

    @pytest.mark.parametrize("decoder_cls", _R3_DECODER_PARAMS)
    def test_r3_infers_dtypes_once(self, decoder_cls):
        """
        Given: A decoder with two attention blocks
        When: Apply R3, which inserts two online Hadamards per block
        Then: The graph's dtypes are inferred once for the whole pass, not per Hadamard
        """
        model = _export_decoder_with_pkv(decoder_cls())
        # Patch the name in rotation_primitives, so that only its shape inference is
        # counted, not the one that supergroup fusion runs
        with patch.object(
            rotation_primitives,
            "ShapeInferencePass",
            wraps=rotation_primitives.ShapeInferencePass,
        ) as shape_inference:
            apply_spinquant(model, enable_r1=False, enable_r3=True)

        assert shape_inference.call_count == 1

    def test_rotate_bfloat16_external_embedding(self):
        """
        Given: A bfloat16 embedding tensor
        When: Rotate it with R1
        Then: It stays bfloat16 and holds W @ R1, rounded to bfloat16
        """
        torch.manual_seed(0)
        embedding = torch.randn(_VOCAB, _H).to(torch.bfloat16)
        R1 = hadamard_rotation_matrix(_H)
        expected = (embedding.double() @ torch.from_numpy(R1)).to(torch.bfloat16)

        _rotate_external_embedding(embedding, R1)

        assert embedding.dtype == torch.bfloat16
        assert torch.equal(embedding, expected)

    @pytest.mark.cuda
    @pytest.mark.skip_on_windows_arm64("transformers is not available on Windows ARM64")
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_r1_r2_r3_preserves_output(
        self, add_genai_tests_path, offline_hf_configs, dtype
    ):
        """
        Given: A two-layer Qwen3 exported in float16 / bfloat16
        When: Apply R1, R2 and R3
        Then: The model runs, and its output matches the unrotated model's up to
              rounding the rotated weights to the model's dtype
        """
        # ORT's CPU EP has too few bfloat16 kernels to run the model
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            pytest.skip("CUDA EP not available")
        from GenAILab.qai_hub_lm.backends.onnx.llm import LLM_ONNX
        from GenAILab.qai_hub_lm.backends.onnx.export_utils import (
            get_model_checkpoint_path,
        )

        model_id = "Qwen/Qwen3-0.6B"
        torch.manual_seed(0)
        cache_dir = get_model_checkpoint_path(model_id)
        try:
            with force_random_weight_init(vocab_size=1024):
                entry = LLM_ONNX.instantiate_float_model(
                    model_id, 32, 16, small_model=True, dtype=dtype
                )
        finally:
            shutil.rmtree(cache_dir, ignore_errors=True)
        model = entry.backbone

        float_np_dtype = np.float16 if dtype == torch.float16 else ml_dtypes.bfloat16
        rng = np.random.default_rng(0)
        inputs = {
            "input_ids": rng.integers(0, 1000, (1, 16), dtype=np.int32),
            "attention_mask": np.zeros((1, 1, 16, 32), dtype=float_np_dtype),
            "position_ids": np.arange(16, dtype=np.int32).reshape(1, 16),
        }
        # An empty KV cache: past K is not rotated by R3, so it must be zero to
        # leave the output unchanged.
        for i in range(2):
            for kind in ("key", "value"):
                inputs[f"past_{kind}_{i}_in"] = np.zeros(
                    (1, 8, 16, 128), dtype=float_np_dtype
                )

        def run(model):
            session = OrtInferenceSession(model, ["CUDAExecutionProvider"])
            return _run_session_to_numpy(session, inputs)[0].astype(np.float32)

        logits_before = run(model)
        topology = analyze_llm_topology(model, entry.config.model_type)
        apply_spinquant(
            model, enable_r1=True, enable_r2=True, enable_r3=True, topology=topology
        )
        logits_after = run(model)

        # Rounding the rotated weights costs ~0.2% of the logit range in float16
        # and ~2% in bfloat16, which has 3 fewer mantissa bits
        atol = (0.005 if dtype == torch.float16 else 0.04) * np.abs(logits_before).max()
        assert np.allclose(logits_after, logits_before, atol=atol)


class TestTopologyArgument:
    """``apply_spinquant`` takes the structure it rotates from an ``LlmTopology``.

    Discovering that structure belongs to ``llm_topology``; SpinQuant only rotates
    what it reports. These tests pin the handoff: the explicit-topology path, the
    fallback that still analyzes internally (and warns), and the errors raised when
    a topology cannot place the rotations on the model being rotated.
    """

    @staticmethod
    def _model():
        torch.manual_seed(0)
        return _export_decoder_with_ids(LlamaStyleDecoder())

    @staticmethod
    def _initializers(model: onnx.ModelProto) -> dict:
        """Every initializer of ``model``, by name, copied out of the proto."""
        return {
            init.name: numpy_helper.to_array(init).copy()
            for init in model.graph.initializer
        }

    def _assert_unrotated(self, model: onnx.ModelProto, before: dict):
        """Assert no initializer changed — the caller's model was left untouched."""
        after = self._initializers(model)
        assert after.keys() == before.keys()
        for name, arr_before in before.items():
            assert np.array_equal(arr_before, after[name]), name

    def test_explicit_topology_matches_internal_analysis(self):
        """An explicit topology must rotate exactly as internal analysis does.

        Passing a topology cannot change which weights get rotated or how, so the
        argument is safe to adopt: rotate two copies of one model, one each way, and
        require every initializer to come out identical.
        """
        internal, explicit = self._model(), self._model()
        assert (
            self._initializers(internal).keys() == self._initializers(explicit).keys()
        )

        with pytest.warns(UserWarning, match="may become required"):
            apply_spinquant(internal, enable_r1=True, enable_r2=True)
        apply_spinquant(
            explicit,
            enable_r1=True,
            enable_r2=True,
            topology=analyze_llm_topology(explicit, STRUCTURAL_MODEL_TYPE),
        )

        from_internal = self._initializers(internal)
        from_explicit = self._initializers(explicit)
        assert from_explicit.keys() == from_internal.keys()
        for name, arr in from_internal.items():
            assert np.array_equal(arr, from_explicit[name]), name

    def test_explicit_topology_does_not_warn(self):
        """Passing a topology is the supported call; it must stay warning-free."""
        model = self._model()
        topology = analyze_llm_topology(model, STRUCTURAL_MODEL_TYPE)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            apply_spinquant(model, topology=topology)

        assert not [
            warning
            for warning in caught
            if "may become required" in str(warning.message)
        ]

    def test_topology_without_blocks_raises(self):
        """An empty topology means SpinQuant has nothing to rotate — say so."""
        model = self._model()
        init_before = self._initializers(model)

        with pytest.raises(ValueError, match="no decoder blocks"):
            apply_spinquant(model, topology=LlmTopology())

        self._assert_unrotated(model, init_before)

    def test_topology_without_hidden_size_raises(self):
        """R1's Hadamard has no dimension without ``hidden_size``."""
        model = self._model()
        topology = analyze_llm_topology(model, STRUCTURAL_MODEL_TYPE)
        topology.hidden_size = None

        with pytest.raises(ValueError, match="hidden_size is None"):
            apply_spinquant(model, topology=topology)

    def test_topology_without_active_norms_raises(self):
        """No active norms must raise rather than silently skip norm fusion.

        This is the one missing field that would not fail on its own: R1 would fuse
        no gammas and then rotate around them, changing the model's outputs. So the
        error matters more than the others — assert the model is left alone too.
        """
        model = self._model()
        topology = analyze_llm_topology(model, STRUCTURAL_MODEL_TYPE)
        topology.active_norms = []
        init_before = self._initializers(model)

        with pytest.raises(ValueError, match="active_norms is empty"):
            apply_spinquant(model, topology=topology)

        self._assert_unrotated(model, init_before)

    def test_topology_naming_absent_nodes_raises_before_rotating(self):
        """A topology that does not describe the model fails before any mutation.

        Stands in for a topology analyzed from a different (or since-modified) model.
        ``resolve_topology`` catches it while the context is being built, which is
        what keeps ``apply_spinquant``'s all-or-nothing promise: the caller's proto
        must come back unrotated rather than half-rotated.
        """
        model = self._model()
        topology = analyze_llm_topology(model, STRUCTURAL_MODEL_TYPE)
        topology.blocks[0].o_proj = ["no_such_node_in_this_graph"]
        init_before = self._initializers(model)

        with pytest.raises(ValueError, match="Cannot resolve node"):
            apply_spinquant(model, topology=topology)

        self._assert_unrotated(model, init_before)


class TestTopologySurvivesRotation:
    """A topology analyzed before SpinQuant stays usable by a later technique.

    A caller that analyzes the float model once and then runs SpinQuant followed by
    another topology consumer (AdaScale, in the GenAI Lab weekly recipes) hands the
    *pre-rotation* topology to that second consumer. That is only sound because
    SpinQuant never renames an existing tensor: it inserts new values and rewires
    consumers, and norm fusion resets gamma rather than removing it.

    These tests pin that property, since the alternative — a silently stale
    topology — surfaces far downstream as an opaque onnxruntime failure. The block
    boundaries matter most: they are the whole of what AdaScale reads from a
    topology, and what it slices the graph on.
    """

    @staticmethod
    def _boundary_names(topology: LlmTopology) -> list:
        """Every residual-stream boundary name, flattened in block order."""
        return [
            name
            for block in topology.blocks
            for name in (block.residual_input, block.residual_output)
        ]

    @staticmethod
    def _value_names(model: onnx.ModelProto) -> set:
        """Every value name present in ``model``'s graph."""
        ir_model = onnx_ir.from_proto(model)
        return set(onnx_ir.convenience.create_value_mapping(ir_model.graph))

    @pytest.mark.parametrize(
        "rotations",
        [
            pytest.param({"enable_r1": True}, id="r1"),
            pytest.param({"enable_r1": False, "enable_r3": True}, id="r3"),
            pytest.param({"enable_r1": True, "enable_r3": True}, id="r1_r3"),
        ],
    )
    def test_block_boundaries_survive_rotation(self, rotations):
        """Every pre-rotation block boundary still names a tensor after rotating.

        Purpose: this is the invariant that lets one up-front analysis serve both
            SpinQuant and a later AdaScale. R1 fuses gammas and may splice an online
            Hadamard; R3 inserts MatMuls on the Q and K paths. None of that may
            rename a residual-stream boundary.
        Pass criteria: the boundary names read off the topology before
            ``apply_spinquant`` are all still present in the rotated graph.
        """
        torch.manual_seed(0)
        model = _export_decoder_with_pkv(LlamaStyleDecoder())
        topology = analyze_llm_topology(model, STRUCTURAL_MODEL_TYPE)
        boundaries = self._boundary_names(topology)
        assert boundaries and all(name is not None for name in boundaries)

        apply_spinquant(model, topology=topology, **rotations)

        # Pass: the rotated graph still carries every boundary tensor, so the
        # pre-rotation topology remains a valid description of where the blocks are.
        missing = sorted(set(boundaries) - self._value_names(model))
        assert not missing, f"rotation renamed boundary tensor(s): {missing}"

    def test_adascale_accepts_pre_rotation_topology(self):
        """AdaScale's own boundary validation passes on a pre-rotation topology.

        Purpose: asserting the names survive is only half the claim — what matters
            is that the consumer accepts them. This drives AdaScale's actual
            validation (the check that raises "not present in the model being
            optimized") against a rotated graph, rather than re-implementing it.
        Pass criteria: no error from the boundary validation after rotation.
        """
        from aimet_onnx.adascale.adascale_optimizer import (
            _block_boundaries_from_topology,
            _validate_boundaries_in_graph,
        )

        torch.manual_seed(0)
        model = _export_decoder_with_pkv(LlamaStyleDecoder())
        topology = analyze_llm_topology(model, STRUCTURAL_MODEL_TYPE)

        apply_spinquant(model, topology=topology, enable_r1=True, enable_r3=True)

        # Pass: AdaScale can still resolve every block it would optimize.
        rotated_ir = onnx_ir.from_proto(model)
        _validate_boundaries_in_graph(
            rotated_ir.graph, _block_boundaries_from_topology(topology)
        )


class TestNoConnectedGraphDependency:
    """SpinQuant and llm_topology analyze and rewrite the graph on ``onnx_ir`` alone.

    A ConnectedGraph goes stale the moment a node is inserted, and its ``Op`` /
    ``Product`` objects need side tables for what an ``onnx_ir.Value`` already
    knows. Re-introducing an import of either would quietly re-couple these
    packages to that representation, so it is asserted against rather than
    reviewed for.

    ``llm_topology`` is in scope alongside ``spinquant`` because the
    ConnectedGraph-flavored topology (``cg_adapter``) and the ``Product``-typed
    weight helpers (``weight_utils``) that used to live there are gone: the whole
    package is now CG-free, and nothing but this test keeps it that way.
    """

    BANNED_MODULES = {
        "aimet_onnx.meta.connectedgraph",
        "aimet_onnx.meta.operations",
        "aimet_onnx.meta.product",
    }

    PACKAGES = (
        "aimet_onnx.spinquant",
        "aimet_onnx.llm_topology",
    )

    @pytest.mark.parametrize("package_name", PACKAGES)
    def test_no_connectedgraph_imports(self, package_name):
        """No module under the package may import ConnectedGraph types."""
        import ast
        import importlib
        import pathlib

        package = importlib.import_module(package_name)

        package_root = pathlib.Path(package.__file__).parent
        sources = sorted(package_root.rglob("*.py"))
        assert sources, f"no sources found under {package_root}"

        offenders = []
        for source in sources:
            tree = ast.parse(source.read_text(), filename=str(source))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imported = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    imported = [node.module] if node.module else []
                else:
                    continue
                for name in imported:
                    if name in self.BANNED_MODULES:
                        offenders.append(
                            f"{source.relative_to(package_root)}:{node.lineno} "
                            f"imports {name}"
                        )

        assert not offenders, "ConnectedGraph dependency reintroduced:\n" + "\n".join(
            offenders
        )
