# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

"""Topology analysis of hyper-connection (Qwen4-style) decoders.

Runs on :class:`~.models.style_decoders.HyperConnectionStyleDecoder`: three
layers over two parallel residual streams, a per-layer-embedding stand-in in
layer 1, a final mixer and lm_head, and no active norm anywhere.
"""

import copy
import io
import re

import onnx
import onnx_ir
import pytest
import torch

from aimet_onnx.adascale.adascale_optimizer import (
    _block_boundaries_from_topology as adascale_block_boundaries,
)
from aimet_onnx.spinquant.spinquant import (
    _validate_topology as spinquant_validate_topology,
)

from aimet_onnx.llm_topology import analyze_llm_topology, ir_analysis, resolve_topology
from aimet_onnx.llm_topology.ir_adapter import IrHyperConnectionBlockTopology
from aimet_onnx.llm_topology.norm_detection import (
    find_active_norms_in_ir,
    find_grouped_norms_in_ir,
)
from aimet_onnx.llm_topology.topology import (
    ACTIVE_NORM_MODEL_TYPES,
    HYPER_CONNECTION_MODEL_TYPES,
)
from aimet_onnx.llm_topology.topology_types import (
    BlockKind,
    HyperConnectionBlockTopology,
)

from .models.style_decoders import (
    _H,
    _HC,
    _HEAD_DIM,
    _B,
    _SEQ,
    _VOCAB,
    HyperConnectionStyleDecoder,
    LlamaStyleDecoder,
    _export_decoder_with_ids,
)

_MODEL_TYPE = "qwen4_moe_text"
_NUM_LAYERS = 3
_PLE_LAYER = 1


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return _export_decoder_with_ids(HyperConnectionStyleDecoder())


@pytest.fixture(scope="module")
def topology(model):
    return analyze_llm_topology(model, _MODEL_TYPE)


def _topo(model):
    ir_model = ir_analysis.build_analysis_ir(model)
    return ir_model, ir_analysis.topological_index(ir_model)


def _producer_topo(ir_model, topo_index, tensor_name):
    return topo_index[ir_analysis.node_by_output_tensor(ir_model)[tensor_name]]


class TestGroupedNorms:
    def test_grouped_norms_are_found_and_never_active(self, model):
        """Every hc_norm and the PLE norm are grouped norms; none is an active norm."""
        ir_model, topo_index = _topo(model)
        grouped = find_grouped_norms_in_ir(ir_model, topo_index)
        # 2 gated residuals per layer + the final mixer + the PLE stand-in's norm
        assert len(grouped) == 2 * _NUM_LAYERS + 1 + 1
        assert find_active_norms_in_ir(ir_model, topo_index) == []

    def test_gated_residual_norms_are_not_foldable(self, model):
        """The normed streams also feed the gate product, so folding the scale
        into the mixing linears would drop it from that path."""
        ir_model, topo_index = _topo(model)
        gated = [
            norm
            for norm in find_grouped_norms_in_ir(ir_model, topo_index)
            if norm.downstream_linears
        ]
        assert len(gated) == 2 * _NUM_LAYERS + 1
        for norm in gated:
            assert norm.elementwise_consumers
            assert not norm.foldable
            assert (norm.num_groups, norm.group_size) == (_HC, _H)

    def test_per_layer_embedding_norm_feeds_no_linear(self, model):
        ir_model, topo_index = _topo(model)
        nodes = ir_analysis.node_by_name(ir_model)
        (ple_norm,) = [
            norm
            for norm in find_grouped_norms_in_ir(ir_model, topo_index)
            if not norm.downstream_linears
        ]
        assert nodes[ple_norm.scale_mul].name.startswith(f"/layers.{_PLE_LAYER}/ple/")


class TestHyperConnectionTopology:
    def test_qwen4_model_types_are_routed_here(self, model):
        assert not HYPER_CONNECTION_MODEL_TYPES & ACTIVE_NORM_MODEL_TYPES
        for model_type in HYPER_CONNECTION_MODEL_TYPES:
            blocks = analyze_llm_topology(model, model_type).blocks
            assert [block.kind for block in blocks] == [
                BlockKind.HYPER_CONNECTION
            ] * _NUM_LAYERS

    def test_one_block_per_layer_with_its_gated_residuals(self, topology):
        assert len(topology.blocks) == _NUM_LAYERS
        for i, block in enumerate(topology.blocks):
            assert isinstance(block, HyperConnectionBlockTopology)
            assert block.num_streams == _HC
            assert block.attn_mix.linears == [
                f"/layers.{i}/attn_hyper_connection/input_mix_weight_down/MatMul",
                f"/layers.{i}/attn_hyper_connection/block_inject_weight/MatMul",
            ]
            assert block.mlp_mix.linears == [
                f"/layers.{i}/mlp_hyper_connection/input_mix_weight_down/MatMul",
                f"/layers.{i}/mlp_hyper_connection/block_inject_weight/MatMul",
            ]

    def test_blocks_tile_the_residual_stream(self, topology):
        for prev, nxt in zip(topology.blocks, topology.blocks[1:]):
            assert prev.residual_output == nxt.residual_input

    def test_first_block_starts_at_the_stream_expansion(self, model, topology):
        """Block 0 starts where the embedding is repeated into the streams."""
        ir_model, topo_index = _topo(model)
        producer = ir_analysis.node_by_output_tensor(ir_model)[
            topology.blocks[0].residual_input
        ]
        assert producer.name.startswith("/Tile") or producer.op_type == "Tile"
        assert topology.embed_tokens == ["/embed_tokens/Gather"]

    def test_per_layer_embedding_belongs_to_its_own_layer(self, model, topology):
        """The PLE add precedes the layer's attention gated residual, so the layer
        must start before it, at the previous layer's output."""
        ir_model, topo_index = _topo(model)
        block = topology.blocks[_PLE_LAYER]
        start = _producer_topo(ir_model, topo_index, block.residual_input)
        end = _producer_topo(ir_model, topo_index, block.residual_output)
        ple_nodes = [
            node
            for node in ir_model.graph
            if (node.name or "").startswith(f"/layers.{_PLE_LAYER}/ple/")
        ]
        assert ple_nodes
        assert all(start < topo_index[node] <= end for node in ple_nodes)

    def test_lm_head_is_not_the_mixer(self, topology):
        assert topology.lm_head == ["/lm_head/MatMul"]
        assert topology.hyper_connection_mixer == [
            "/hyper_connection_mixer/input_mix_weight_down/MatMul"
        ]

    def test_dims_are_those_of_one_stream(self, topology):
        assert topology.hidden_size == _H
        assert topology.head_dim == _HEAD_DIM

    def test_grouped_norms_kept_apart_from_active_norms(self, topology):
        assert topology.active_norms == []
        assert len(topology.grouped_norms) == 2 * _NUM_LAYERS + 2

    def test_resolves_onto_the_faithful_graph(self, model, topology):
        resolved = resolve_topology(topology, onnx_ir.from_proto(model))
        for block, ir_block in zip(topology.blocks, resolved.blocks):
            assert isinstance(ir_block, IrHyperConnectionBlockTopology)
            assert ir_block.kind is BlockKind.HYPER_CONNECTION
            assert ir_block.residual_input.name == block.residual_input
            assert ir_block.residual_output.name == block.residual_output
            assert [node.name for node in ir_block.attn_mix.nodes] == (
                block.attn_mix.linears
            )


class TestRejections:
    def test_graph_without_gated_residuals_raises(self):
        llama = _export_decoder_with_ids(LlamaStyleDecoder())
        with pytest.raises(ValueError, match="No hyper-connection gated residuals"):
            analyze_llm_topology(llama, _MODEL_TYPE)

    def test_miswired_layer_raises(self):
        torch.manual_seed(0)
        model = _export_decoder_with_ids(HyperConnectionStyleDecoder(miswired_layer=1))
        with pytest.raises(ValueError, match="does not read the residual written"):
            analyze_llm_topology(model, _MODEL_TYPE)

    def test_unrelated_add_on_a_stream_is_not_its_write_back(self):
        """An Add reading the attention stream that the gated residual's linears do
        not feed is not mistaken for the gated residual's combine."""
        torch.manual_seed(0)
        model = _export_decoder_with_ids(
            HyperConnectionStyleDecoder(extra_stream_reader_layer=0)
        )
        blocks = analyze_llm_topology(model, _MODEL_TYPE).blocks
        assert len(blocks) == _NUM_LAYERS
        for prev, nxt in zip(blocks, blocks[1:]):
            assert prev.residual_output == nxt.residual_input

    def test_gated_residuals_from_different_layers_raise(self, model):
        """Structure pairs them; the module paths say they belong to different layers."""
        renamed = copy.deepcopy(model)
        for node in renamed.graph.node:
            node.name = node.name.replace(
                "/layers.1/mlp_hyper_connection/", "/layers.7/mlp_hyper_connection/"
            )
        with pytest.raises(ValueError, match=r"same 'layers.<N>' module"):
            analyze_llm_topology(renamed, _MODEL_TYPE)

    def test_spinquant_and_adascale_reject_hyper_connection_blocks(self, topology):
        unsupported = re.escape(
            str({i: "hyper_connection" for i in range(_NUM_LAYERS)})
        )
        with pytest.raises(ValueError, match=r"SpinQuant .*" + unsupported):
            spinquant_validate_topology(topology)
        with pytest.raises(ValueError, match=r"AdaScale .*" + unsupported):
            adascale_block_boundaries(topology)


def test_dynamo_export_is_cross_checked_through_metadata():
    """Dynamo names nodes ``node_*``; layer indices come from ``namespace`` metadata."""
    torch.manual_seed(0)
    buf = io.BytesIO()
    torch.onnx.export(
        HyperConnectionStyleDecoder().eval(),
        (torch.randint(0, _VOCAB, (_B, _SEQ)),),
        buf,
        input_names=["input"],
        output_names=["output"],
        dynamo=True,
    )
    model = onnx.load_from_string(buf.getvalue())
    assert not any(node.name.startswith("/") for node in model.graph.node)

    topology = analyze_llm_topology(model, _MODEL_TYPE)
    assert [block.kind for block in topology.blocks] == [
        BlockKind.HYPER_CONNECTION
    ] * _NUM_LAYERS
    assert len(topology.lm_head) == 1

    # The cross-check is live: moving one gated residual to another layer fails.
    # Namespace entries are full dotted paths, the layer's own ('layers.1')
    # included, so every occurrence is renamed.
    for node in model.graph.node:
        for prop in node.metadata_props:
            if (
                prop.key == "namespace"
                and "layers.1.mlp_hyper_connection" in prop.value
            ):
                prop.value = prop.value.replace("layers.1", "layers.7")
    with pytest.raises(ValueError, match=r"same 'layers.<N>' module"):
        analyze_llm_topology(model, _MODEL_TYPE)
