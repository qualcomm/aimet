# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

"""onnx_ir primitives shared by the LLM decoder-stack analyzers.

Every analyzer in this package works on an *analysis IR model*: a private
:class:`onnx_ir.Model` derived from the caller's graph — a ``ModelProto`` or
an :class:`onnx_ir.Model`, either the float graph or a ``QuantizationSimModel``
graph with ``QcQuantizeOp``\\ s still attached — by

1. converting/cloning into a private onnx_ir copy — the caller's model is
   never mutated;
2. stripping quantizer nodes, so a ``QuantizationSimModel`` graph presents the
   same topology and the same tensor names as the float graph it was built
   from; and
3. fusing decomposed RMSNorm patterns into single ``RMSNormalization``
   supergroup nodes, so norm detection becomes a node-type lookup instead of a
   multi-op pattern match.

Step 2 is a correctness requirement, not an optimization. A sim graph
interleaves ``QcQuantizeOp`` between every producer and consumer, which
(a) prevents the RMSNorm fusion from matching at all, (b) hides every static
weight behind a quantizer, so no linear looks weighted, and (c) renames every
*consumed* tensor from ``T`` to ``T_updated`` while leaving ``T`` on the
producer. Callers such as adascale pass the sim graph itself (``sim.ir_model``,
quantizers still attached) and rely on step 2 above to strip them inside this
module; the un-suffixed names this module returns are then fed back to that
same sim graph, so the un-suffixed names are the contract.

Unlike ConnectedGraph ``Product``\\ s, an :class:`onnx_ir.Value` already knows
its producer and its consumers, so the analyzers here need no producer/consumer
side tables — only topological indices, which node objects do not carry.
"""

from typing import Dict, List, Optional, Union

import onnx_ir

from aimet_onnx.common.utils import AimetLogger
from aimet_onnx.graph_passes.fusions import fuse_supergroups, is_fused_supergroup
from aimet_onnx.ir_utils import (
    _subgraphs,
    get_weight_value,
    is_static,
    remove_quantizers,
    static_tensor,
)
from aimet_onnx.utils import ModelProto

_logger = AimetLogger.get_area_logger(AimetLogger.LogAreas.LlmTopology)

#: Weighted-projection node types.
LINEAR_TYPES = frozenset(("MatMul", "Gemm", "Conv"))
#: Token-embedding lookup node types.
EMBEDDING_TYPES = frozenset(("Gather",))
SOFTMAX_TYPES = frozenset(("Softmax",))

#: Node types that only reshape/reformat activations without changing the
#: mathematical relationship between a norm's gamma and a downstream linear
#: weight, so a read-group walk crosses them transparently.
GRID_PRESERVING_TYPES = frozenset(
    (
        "Unsqueeze",
        "Squeeze",
        "Transpose",
        "Reshape",
        "Flatten",
        "Cast",
    )
)

#: Fused norm op type produced by the ``RMSNormalization`` supergroup fusion.
RMS_NORM_TYPE = "RMSNormalization"

#: Input index carrying the weight of a MatMul / Gemm / Conv. The same index for
#: all three by ONNX convention, and the same value ConnectedGraph uses.
WEIGHT_INDEX = 1

#: Input index carrying the bias of a ``Gemm`` (``C``) or a ``Conv`` (``B``).
#: ``MatMul`` has no bias input; its bias is a separate downstream ``Add``.
BIAS_INDEX = 2


def build_analysis_ir(model: Union[ModelProto, onnx_ir.Model]) -> onnx_ir.Model:
    """Return a private, quantizer-free, RMSNorm-fused onnx_ir view of ``model``.

    ``model`` is not mutated: a ``ModelProto`` is converted via
    :func:`onnx_ir.from_proto` and an :class:`onnx_ir.Model` is copied via
    :meth:`onnx_ir.Model.clone`, either way building a separate object graph
    that every step below touches exclusively. Tensor *data* is shared by
    reference (no weight copies), and nothing here rewrites weights.

    :param model: ``ModelProto`` or :class:`onnx_ir.Model` to analyze. May be
        a float graph or a ``QuantizationSimModel`` graph (``sim.ir_model``,
        quantizers still attached).
    :return: The analysis IR model, topologically sorted.
    """
    ir_model = (
        model.clone() if isinstance(model, onnx_ir.Model) else onnx_ir.from_proto(model)
    )

    # Sorted up front so every index built below is a topological index, and
    # again after fusion because the rewriter splices in replacement nodes.
    ir_model.graph.sort()
    remove_quantizers(ir_model)
    fuse_supergroups(ir_model, patterns=[RMS_NORM_TYPE])
    ir_model.graph.sort()
    return ir_model


def topological_index(ir_model: onnx_ir.Model) -> Dict[onnx_ir.Node, int]:
    """Return ``{node: topological index}`` over the main graph.

    Keyed by the node itself: ``onnx_ir.Node`` hashes by identity, and a node
    object is a stabler key than its name.

    A node inside a subgraph (e.g. an MoE expert in an ``If`` branch) takes the
    index of the main-graph node that holds it, so a walk that reaches it orders
    and fences it where that node runs. Indices stay positions in
    ``ir_model.graph``.
    """
    index: Dict[onnx_ir.Node, int] = {}
    for position, node in enumerate(ir_model.graph):
        index[node] = position
        for subgraph in _subgraphs(node):
            for inner in onnx_ir.traversal.RecursiveGraphIterator(subgraph):
                index[inner] = position
    return index


def tensor_to_first_consumer_index(
    ir_model: onnx_ir.Model,
    topo_index: Dict[onnx_ir.Node, int],
) -> Dict[str, int]:
    """Return ``{tensor name: topological index}`` over first ``inputs[0]`` consumers.

    NOTE: Assumes a decoder block's norm is the first op consuming the residual
      edge. That edge also feeds a later residual ``Add``; ``setdefault`` keeps
      the norm because it precedes the Add in topological order (true for
      pre-norm decoders).
    """
    tensor_to_index: Dict[str, int] = {}
    for node in ir_model.graph:
        if node.inputs and node.inputs[0] is not None and node.inputs[0].name:
            tensor_to_index.setdefault(node.inputs[0].name, topo_index[node])
    return tensor_to_index


def node_by_name(ir_model: onnx_ir.Model) -> Dict[str, onnx_ir.Node]:
    """Return ``{node name: node}`` over the main graph.

    The topology reports nodes by name, so this is how a reported name is turned
    back into its IR node. Names are required (see :func:`node_name`).
    """
    return {node_name(node): node for node in ir_model.graph}


def node_by_output_tensor(ir_model: onnx_ir.Model) -> Dict[str, onnx_ir.Node]:
    """Return ``{output tensor name: producing node}`` over the main graph."""
    return {
        output.name: node
        for node in ir_model.graph
        for output in node.outputs
        if output.name
    }


def get_bias_value(node: onnx_ir.Node) -> Optional[onnx_ir.Value]:
    """Return the static bias Value of a MatMul/Gemm/Conv node, or None.

    Writing layers (o_proj, down_proj, patch_embed) whose output lands in the
    residual stream must have their bias transformed alongside their weight, so
    a caller rotating such a layer needs the bias tensor too.

    Handles the two ONNX spellings:

    * ``Gemm`` / ``Conv``: the bias is input :data:`BIAS_INDEX`.
    * ``MatMul``: no bias input, so the bias is the static operand of a
      downstream ``Add``.

    :param node: A MatMul, Gemm, or Conv node.
    :return: The bias Value, or None when the layer has no static bias.
    """
    if node.op_type in ("Gemm", "Conv"):
        if len(node.inputs) > BIAS_INDEX and is_static(node.inputs[BIAS_INDEX]):
            return node.inputs[BIAS_INDEX]
        return None

    if node.op_type == "MatMul" and node.outputs:
        for consumer in node.outputs[0].consumers():
            if consumer.op_type != "Add":
                continue
            for operand in consumer.inputs:
                if is_static(operand):
                    return operand
    return None


def is_weighted_linear(node: onnx_ir.Node) -> bool:
    """Return True if ``node`` is a MatMul/Gemm/Conv with a static weight."""
    return node.op_type in LINEAR_TYPES and get_weight_value(node)[0] is not None


def is_dynamic_matmul(node: onnx_ir.Node) -> bool:
    """Return True if ``node`` is a MatMul with no static weight (both inputs dynamic)."""
    return node.op_type == "MatMul" and get_weight_value(node)[0] is None


def row_scaled_operand(node: onnx_ir.Node) -> Optional[onnx_ir.Value]:
    """Return the operand ``node`` scales row by row, if it is such a ``Mul``.

    One operand's last dimension is 1 and the other's is not, so the product
    scales each row (e.g. each token's hidden vector) by a single number. Such a
    Mul commutes with any linear map over the last axis: a norm's gamma, or a
    rotation of the hidden axis, passes through it unchanged. A predicated MoE
    has one on each side of every expert, the routing mask on its input and the
    routing weight on its output.

    :return: The operand being scaled, or None if ``node`` is not such a Mul or
        an operand's shape is unknown.
    """
    if node.op_type != "Mul" or len(node.inputs) != 2:
        return None
    lhs, rhs = node.inputs
    lhs_dim, rhs_dim = _last_dim(lhs), _last_dim(rhs)
    if lhs_dim is None or rhs_dim is None:
        return None
    if rhs_dim == 1 and lhs_dim != 1:
        return lhs
    if lhs_dim == 1 and rhs_dim != 1:
        return rhs
    return None


def _last_dim(value: Optional[onnx_ir.Value]) -> Optional[int]:
    """Return the static size of ``value``'s last axis, or None if unknown."""
    if value is None or value.shape is None or len(value.shape) == 0:
        return None
    dim = value.shape[-1]
    return dim if isinstance(dim, int) else None


def is_embedding_table_gather(node: onnx_ir.Node) -> bool:
    """Return True if ``node`` is a token-embedding ``Gather`` (data is a 2-D table).

    A real embedding ``Gather`` has the embedding *table* as its first (data)
    input — a static rank-2 ``[vocab, hidden]`` initializer. Other Gathers in
    the prologue (e.g. position-id lookups, ``shape``-derived indexers) hold
    static scalar or 1-D constants on input 0 and must be excluded.
    """
    if node.op_type not in EMBEDDING_TYPES or not node.inputs:
        return False
    table = static_tensor(node.inputs[0])
    return table is not None and len(table.shape) >= 2


def is_rms_norm(node: onnx_ir.Node) -> bool:
    """Return True if ``node`` is a fused AIMET ``RMSNormalization`` supergroup call."""
    return node.op_type == RMS_NORM_TYPE and is_fused_supergroup(node)


def node_name(node: onnx_ir.Node) -> str:
    """Return ``node``'s name, which every node AIMET analyzes is required to have.

    :raises ValueError: If ``node`` is unnamed. Exporters name their nodes and
        ``quantsim._fill_missing_node_names`` fills in any that are missing, so an
        unnamed node here means the graph never went through either — better to
        say so than to invent a placeholder that cannot be resolved later.
    """
    if not node.name:
        raise ValueError(
            f"Node of type '{node.op_type}' (outputs "
            f"{[out.name for out in node.outputs]}) has no name. LLM topology "
            "analysis identifies nodes by name; run the model through an exporter "
            "that names its nodes."
        )
    return node.name


def node_names(nodes: List[onnx_ir.Node]) -> List[str]:
    """Return the names of ``nodes``, in order."""
    return [node_name(node) for node in nodes]


def sorted_by_topology(
    nodes: List[onnx_ir.Node],
    topo_index: Dict[onnx_ir.Node, int],
) -> List[onnx_ir.Node]:
    """Return ``nodes`` in topological order.

    The graph walks below use a LIFO worklist, whose completion order depends on
    branch shape, so their results need re-sorting even though the graph itself is
    sorted. This makes every reported group deterministic and its reading order
    match the graph.
    """
    return sorted(nodes, key=lambda node: topo_index.get(node, -1))
