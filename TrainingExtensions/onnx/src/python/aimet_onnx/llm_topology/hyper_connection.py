# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

"""Decoder blocks of hyper-connection models (Qwen4), found from their gated residuals.

In a hyper-connection decoder the residual stream is ``num_streams`` parallel
streams, held as one ``(..., num_streams * hidden)`` tensor. Every attention and
MLP sub-block is wrapped in a *gated residual*::

    normed   = hc_norm(stream)                # grouped RMSNorm, one group per stream
    gates    = f(input_mix_weight_* (normed)) # per-channel mixing gates
    x        = mean_streams(gates * normed)   # the sub-block's single input
    inject   = g(block_inject_weight(normed)) # per-stream injection strengths
    stream   = stream + inject * sublayer(x)  # the "combine" Add, into every stream

A final gated residual without the injection (``hyper_connection_mixer``)
collapses the streams once more before ``lm_head``.

The ``hc_norm`` is a :class:`~.norm_detection.GroupedNorm`, not an active norm:
it has no gamma of its own and its output also feeds the gate product, so the
active-norm machinery neither sees it nor could fold it. This module finds the
blocks from the gated residuals instead, by structure rather than by counting:

1. A gated residual is a grouped norm with downstream weighted linears. Its
   *stream* is the norm's input before regrouping; its *combine* is the ``Add``
   that reads that stream directly and is fed by the gated residual's own
   linears (so an unrelated ``Add`` on the same stream is not mistaken for it).
   The final mixer is the one gated residual without a combine (its un-normed
   input is not reused).
2. Gated residuals pair up in topological order as (attention, MLP): the MLP's
   stream must be exactly the attention's combine output. A layer ends at the
   MLP's combine output.
3. A layer starts where the previous one ended. Its attention stream is either
   that tensor or an ``Add`` of it and work the layer does first (Qwen4's
   per-layer embedding), which therefore belongs to this layer, not the previous.
4. The final mixer must read the last layer's output.

Each of these is checked, and any graph that breaks one is rejected with the
nodes involved rather than turned into a plausible-but-wrong topology. When the
graph carries module paths (torchscript names, or dynamo ``namespace``
metadata), every block's two gated residuals must also come from the same
``layers.<N>`` and the layer indices must be consecutive.
"""

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import onnx_ir

from aimet_onnx.common.utils import AimetLogger
from aimet_onnx.prepare_passes.fix_node_names_in_dynamo_exported_onnx import (
    _get_name_from_metadata,
)

from aimet_onnx.llm_topology import ir_analysis
from aimet_onnx.llm_topology.norm_detection import GroupedNorm
from aimet_onnx.llm_topology.topology_types import (
    HyperConnectionBlockTopology,
    LinearGroup,
)

_logger = AimetLogger.get_area_logger(AimetLogger.LogAreas.LlmTopology)

#: Decoder-layer index in a module path, e.g. ``model.layers.3.attn_hyper_connection``.
_LAYER_INDEX_PATTERN = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")


@dataclass
class _GatedResidual:
    """One gated residual: its grouped norm and where it reads/writes the streams."""

    norm: GroupedNorm
    stream: onnx_ir.Value
    combine: Optional[onnx_ir.Node]
    module_path: Optional[str]

    def describe(self) -> str:
        return f"'{self.norm.norm}' ({self.module_path or 'no module path'})"


def find_hyper_connection_blocks(
    ir_model: onnx_ir.Model,
    grouped_norms: List[GroupedNorm],
    topo_index: Optional[Dict[onnx_ir.Node, int]] = None,
) -> Tuple[List[HyperConnectionBlockTopology], List[str]]:
    """Return the decoder blocks and the final mixer's linears.

    :param ir_model: Analysis IR model the grouped norms were found in.
    :param grouped_norms: Every grouped norm of ``ir_model``, in topological order
        (see :func:`~.norm_detection.find_grouped_norms_in_ir`).
    :param topo_index: Precomputed node → topological index map; computed here
        when omitted.
    :return: ``(blocks, mixer_linears)``. ``mixer_linears`` is empty when the
        graph has no final mixer (e.g. a backbone cut before it).
    :raises ValueError: If the gated residuals do not form the structure above.
    """
    if topo_index is None:
        topo_index = ir_analysis.topological_index(ir_model)
    units = _gated_residuals(ir_model, grouped_norms, topo_index)
    if not units:
        raise ValueError(
            "No hyper-connection gated residuals found: expected grouped RMSNorms "
            "(normalizing regrouped channels, scaled by a trailing constant Mul) "
            f"that feed weighted linears. Found {len(grouped_norms)} grouped "
            "norm(s), none feeding a weighted linear."
        )

    blocks: List[HyperConnectionBlockTopology] = []
    pairs: List[Tuple[_GatedResidual, _GatedResidual]] = []
    mixer: Optional[_GatedResidual] = None
    layer_end: Optional[onnx_ir.Value] = None
    i = 0
    while i < len(units):
        attn = units[i]
        if attn.combine is None:
            mixer = attn
            _check_mixer(mixer, units[i + 1 :], layer_end)
            break
        if i + 1 == len(units):
            raise ValueError(
                f"Gated residual {attn.describe()} has no MLP gated residual after it."
            )
        mlp = units[i + 1]
        if mlp.combine is None or mlp.stream is not attn.combine.outputs[0]:
            raise ValueError(
                f"Gated residual {mlp.describe()} does not read the residual written "
                f"by the attention gated residual {attn.describe()} before it "
                f"('{attn.combine.outputs[0].name}'), so the two cannot be one "
                "decoder layer."
            )
        if layer_end is None:
            layer_start = attn.stream
        elif _enters_layer(layer_end, attn.stream):
            layer_start = layer_end
        else:
            raise ValueError(
                f"Gated residual {attn.describe()} reads '{attn.stream.name}', which "
                f"is neither the previous layer's output '{layer_end.name}' nor an "
                "Add of it."
            )
        layer_end = mlp.combine.outputs[0]
        blocks.append(
            HyperConnectionBlockTopology(
                residual_input=layer_start.name,
                residual_output=layer_end.name,
                attn_hc_norm=attn.norm.norm,
                mlp_hc_norm=mlp.norm.norm,
                attn_mix=LinearGroup(linears=list(attn.norm.downstream_linears)),
                mlp_mix=LinearGroup(linears=list(mlp.norm.downstream_linears)),
                num_streams=attn.norm.num_groups,
            )
        )
        pairs.append((attn, mlp))
        i += 2

    if not blocks:
        raise ValueError(
            f"Hyper-connection mixer {mixer.describe()} found, but no decoder layer "
            "gated residuals before it."
        )
    _check_layer_indices(pairs)
    _logger.debug(
        "Found %d hyper-connection block(s); final mixer: %s.",
        len(blocks),
        mixer.describe() if mixer else None,
    )
    return blocks, list(mixer.norm.downstream_linears) if mixer else []


def _gated_residuals(
    ir_model: onnx_ir.Model,
    grouped_norms: List[GroupedNorm],
    topo_index: Dict[onnx_ir.Node, int],
) -> List[_GatedResidual]:
    """Wrap every grouped norm that feeds a weighted linear with its stream and combine.

    Grouped norms with no downstream linears (e.g. those inside Qwen4's per-layer
    embedding) are not gated residuals and are skipped.
    """
    values = _values_by_name(ir_model)
    nodes = ir_analysis.node_by_name(ir_model)
    units = []
    for norm in grouped_norms:
        if not norm.downstream_linears:
            continue
        stream = values[norm.input_tensor]
        # The combine is the Add that writes this gated residual's sub-block back:
        # it reads the stream and is fed by the gated residual's own linears. Any
        # other Add reading the stream (e.g. a per-layer embedding added to it)
        # is not.
        linears = [nodes[name] for name in norm.downstream_linears]
        adds = [
            node
            for node in stream.consumers()
            if node.op_type == "Add" and _reachable(linears, node, topo_index)
        ]
        unit = _GatedResidual(
            norm=norm,
            stream=stream,
            combine=adds[0] if adds else None,
            module_path=_module_path(nodes[norm.scale_mul]),
        )
        if len(adds) > 1:
            raise ValueError(
                f"Gated residual {unit.describe()}: its stream '{stream.name}' is read "
                f"by {len(adds)} Add ops ({ir_analysis.node_names(adds)}), so which "
                "one writes the sub-block back into it is ambiguous."
            )
        units.append(unit)
    return units


def _check_mixer(
    mixer: _GatedResidual,
    after: List[_GatedResidual],
    layer_end: Optional[onnx_ir.Value],
) -> None:
    if after:
        raise ValueError(
            f"Gated residual {mixer.describe()} writes nothing back into the "
            "residual stream, so it must be the final mixer, but gated residuals "
            f"follow it: {[unit.describe() for unit in after]}."
        )
    if layer_end is not None and mixer.stream is not layer_end:
        raise ValueError(
            f"Final mixer {mixer.describe()} reads '{mixer.stream.name}', not the "
            f"last layer's output '{layer_end.name}'."
        )


def _reachable(
    sources: List[onnx_ir.Node],
    target: onnx_ir.Node,
    topo_index: Dict[onnx_ir.Node, int],
) -> bool:
    """Whether ``target`` consumes, transitively, an output of any of ``sources``.

    Only nodes ordered before ``target`` are explored, so the walk covers the
    sub-block between them rather than the rest of the graph.
    """
    limit = topo_index[target]
    queue, seen = list(sources), set()
    while queue:
        node = queue.pop()
        if node in seen:
            continue
        seen.add(node)
        for successor in node.successors():
            if successor is target:
                return True
            if topo_index.get(successor, limit) < limit:
                queue.append(successor)
    return False


def _enters_layer(layer_end: onnx_ir.Value, stream: onnx_ir.Value) -> bool:
    """Whether ``stream`` is ``layer_end``, or an ``Add`` of it and something else."""
    if stream is layer_end:
        return True
    producer = stream.producer()
    return (
        producer is not None
        and producer.op_type == "Add"
        and any(operand is layer_end for operand in producer.inputs)
    )


def _check_layer_indices(pairs: List[Tuple[_GatedResidual, _GatedResidual]]) -> None:
    """Cross-check the structural pairing against ``layers.<N>`` module paths.

    Skipped (with a debug log) when the graph carries no module paths at all; a
    graph that has them for some gated residuals but not others is rejected.
    """
    indices = [
        (_layer_index(attn.module_path), _layer_index(mlp.module_path))
        for attn, mlp in pairs
    ]
    flat = [index for pair in indices for index in pair]
    if all(index is None for index in flat):
        _logger.debug(
            "Hyper-connection blocks: no 'layers.<N>' module paths in the graph; "
            "relying on structure alone."
        )
        return
    for block_idx, ((attn, mlp), (attn_index, mlp_index)) in enumerate(
        zip(pairs, indices)
    ):
        if attn_index is None or mlp_index is None or attn_index != mlp_index:
            raise ValueError(
                f"Block {block_idx}: gated residuals {attn.describe()} and "
                f"{mlp.describe()} are paired by structure but do not come from the "
                "same 'layers.<N>' module."
            )
    first = indices[0][0]
    if [attn_index for attn_index, _ in indices] != list(
        range(first, first + len(indices))
    ):
        raise ValueError(
            "Hyper-connection blocks are not consecutive decoder layers: module "
            f"layer indices {[attn_index for attn_index, _ in indices]}."
        )


def _module_path(node: onnx_ir.Node) -> Optional[str]:
    """Dotted module path a node was exported from, if the graph records it.

    Torchscript names a node ``/<module path>/<op>``; dynamo names it
    ``node_<op>_<N>`` but records the hierarchy in ``namespace`` metadata.
    """
    name = node.name if node.name and node.name.startswith("/") else None
    name = name or _get_name_from_metadata(node)
    if not name:
        return None
    return ".".join(name.strip("/").split("/")[:-1]) or None


def _layer_index(module_path: Optional[str]) -> Optional[int]:
    match = _LAYER_INDEX_PATTERN.search(module_path or "")
    return int(match.group(1)) if match else None


def _values_by_name(ir_model: onnx_ir.Model) -> Dict[str, onnx_ir.Value]:
    values = {value.name: value for value in ir_model.graph.inputs}
    for node in ir_model.graph:
        for output in node.outputs:
            values[output.name] = output
    return values


__all__ = ["find_hyper_connection_blocks"]
