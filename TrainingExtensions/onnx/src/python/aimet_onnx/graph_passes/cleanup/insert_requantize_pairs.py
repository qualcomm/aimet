# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

"""
Optimization passes that insert/remove explicit requantize Q/DQ pairs for multi-input
ops (e.g. Concat) whose inputs are independently quantized with an encoding that
differs from the op's output encoding.
"""

from typing import Iterable, Tuple

import onnx
import onnx_ir
import onnx_ir.passes.common

from ...ir_utils import unique_name
from ._qdq_utils import _qdq_nodes_equal

_TARGET_OP_TYPES = frozenset({"Concat"})


def _get_output_qdq_pair(
    node: onnx_ir.Node,
) -> tuple[onnx_ir.Node, onnx_ir.Node] | tuple[None, None]:
    if len(node.outputs) != 1:
        return None, None

    out_uses = list(node.outputs[0].uses())

    if not (
        len(out_uses) == 1
        and (q_out := out_uses[0].node)
        and q_out.op_type == "QuantizeLinear"
    ):
        return None, None

    out_q_uses = list(q_out.outputs[0].uses())

    if not (
        len(out_q_uses) == 1
        and (dq_out := out_q_uses[0].node)
        and dq_out.op_type == "DequantizeLinear"
    ):
        return None, None

    return q_out, dq_out


def _get_input_qdq_pairs(
    node: onnx_ir.Node,
) -> Iterable[tuple[int, onnx_ir.Node, onnx_ir.Node]]:
    for i, inp in enumerate(node.inputs):
        if inp is None:
            continue

        if not ((dq := inp.producer()) and dq.op_type == "DequantizeLinear"):
            continue

        q_output = dq.inputs[0]

        if q_output is None:
            continue

        if not ((q := q_output.producer()) and q.op_type == "QuantizeLinear"):
            continue

        yield i, q, dq


class InsertRequantizePairsPass(onnx_ir.passes.InPlacePass):
    """
    Insert explicit requantize Q/DQ pairs on the inputs of ops in ``_TARGET_OP_TYPES``
    (currently just Concat) whose own encoding differs from the op's output encoding.

    Finds patterns like::

        in_i --Q_i--> DQ_i --> Concat --Q_out--> DQ_out

    and, whenever ``Q_i``/``DQ_i`` do not share the exact same scale/zero_point/
    attributes as ``Q_out``/``DQ_out``, rewrites that input edge to::

        in_i --Q_i--> DQ_i --Q_out'--> DQ_out' --> Concat --Q_out--> DQ_out

    where ``Q_out'``/``DQ_out'`` are a clone of ``Q_out``/``DQ_out`` (reusing their
    scale/zero_point tensors and attributes). Inputs whose encoding already matches
    the output's encoding are left untouched, which keeps the exported graph
    unchanged for Concat ops whose quantizers are tied (the common/default case).

    Rewiring targets a single input edge (``node.replace_input_with(i, ...)``)
    rather than renaming every consumer of a tensor, so it is safe even when an
    input feeds multiple ops in addition to the target op.
    """

    def call(self, model: onnx_ir.Model) -> onnx_ir.passes.PassResult:
        modified = False
        graph = model.graph
        existing_names = {n.name for n in graph if n.name} | {
            v.name for n in graph for v in n.outputs if v.name
        }

        for node in list(graph):
            if node.op_type not in _TARGET_OP_TYPES:
                continue

            q_out, dq_out = _get_output_qdq_pair(node)

            if not (q_out and dq_out):
                continue

            for i, q_in, dq_in in _get_input_qdq_pairs(node):
                if _qdq_nodes_equal(q_in, q_out) and _qdq_nodes_equal(dq_in, dq_out):
                    continue

                base_name = node.inputs[i].name or dq_in.name or "concat_input"
                q_name = unique_name(f"{base_name}_requant_q", existing_names)
                existing_names.add(q_name)
                dq_name = unique_name(f"{base_name}_requant_dq", existing_names)
                existing_names.add(dq_name)
                q_out_name = unique_name(f"{base_name}_requant", existing_names)
                existing_names.add(q_out_name)
                dq_out_name = unique_name(f"{base_name}_requant_dq_out", existing_names)
                existing_names.add(dq_out_name)
                q_out_value = onnx_ir.Value(name=q_out_name)
                dq_out_value = onnx_ir.Value(name=dq_out_name)

                new_q = onnx_ir.Node(
                    q_out.domain,
                    q_out.op_type,
                    inputs=[node.inputs[i], q_out.inputs[1], q_out.inputs[2]],
                    attributes=list(q_out.attributes.values()),
                    outputs=[q_out_value],
                    name=q_name,
                )
                new_dq = onnx_ir.Node(
                    dq_out.domain,
                    dq_out.op_type,
                    inputs=[q_out_value, dq_out.inputs[1], dq_out.inputs[2]],
                    attributes=list(dq_out.attributes.values()),
                    outputs=[dq_out_value],
                    name=dq_name,
                )

                graph.insert_after(dq_in, new_q)
                graph.insert_after(new_q, new_dq)
                node.replace_input_with(i, dq_out_value)
                modified = True

        if modified:
            graph.sort()

        return onnx_ir.passes.PassResult(model, modified=modified)


class RemoveRequantizePairsPass(onnx_ir.passes.InPlacePass):
    """
    Inverse of ``InsertRequantizePairsPass``.

    Finds patterns like::

        in_i --Q_i--> DQ_i --Q_out'--> DQ_out' --> Concat --Q_out--> DQ_out

    where ``Q_out'``/``DQ_out'`` are a requantize pair matching Concat's own output
    Q/DQ (``Q_out``/``DQ_out``) exactly, and sit on top of the input's own Q/DQ pair
    (``Q_i``/``DQ_i``). Rewrites that input edge back to::

        in_i --Q_i--> DQ_i --> Concat --Q_out--> DQ_out

    An input whose immediate Q/DQ matches Concat's output but has no Q/DQ pair
    underneath it is left untouched: that is the input's only encoding, not an
    inserted requantize pair, and collapsing it would leave the input unquantized.

    The now-dangling ``Q_out'``/``DQ_out'`` nodes become dead code and should be
    removed by a subsequent ``RemoveUnusedNodesPass``.
    """

    def call(self, model: onnx_ir.Model) -> onnx_ir.passes.PassResult:
        modified = False
        graph = model.graph

        for node in list(graph):
            if node.op_type not in _TARGET_OP_TYPES:
                continue

            q_out, dq_out = _get_output_qdq_pair(node)

            if not (q_out and dq_out):
                continue

            # If q_in/dq_in are equal to q_out/dq_out,
            # rewire the input to the previous DQ node:
            #
            # before: DQ ---> Q ---> DQ --> Concat -> Q ----> DQ
            #       (prev)  (q_in) (dq_in)  (node)  (q_out) (dq_out)
            #
            # after: DQ ------------------> Concat -> Q ----> DQ
            #       (prev)                  (node)  (q_out) (dq_out)
            for i, q_in, dq_in in _get_input_qdq_pairs(node):
                if (
                    _qdq_nodes_equal(q_in, q_out)
                    and _qdq_nodes_equal(dq_in, dq_out)
                    and (prev := q_in.inputs[0].producer())
                    and prev.op_type == "DequantizeLinear"
                ):
                    node.replace_input_with(i, prev.outputs[0])
                    modified = True

        if modified:
            graph.sort()

        return onnx_ir.passes.PassResult(model, modified=modified)


def remove_requantize_pairs(model: onnx.ModelProto) -> Tuple[int, onnx.ModelProto]:
    """
    Remove back-to-back requantize Q/DQ pairs inserted on Concat inputs by
    ``InsertRequantizePairsPass``, recovering each input's own encoding.

    Args:
        model: ONNX ModelProto

    Returns:
        Tuple of (removed_count, optimized_model) where removed_count is the
        number of requantize Q/DQ pairs removed
    """
    ir_model = onnx_ir.from_proto(model)

    onnx_ir.passes.common.RemoveUnusedNodesPass().call(ir_model)
    q_before = sum(1 for n in ir_model.graph if n.op_type == "QuantizeLinear")

    RemoveRequantizePairsPass().call(ir_model)
    onnx_ir.passes.common.RemoveUnusedNodesPass().call(ir_model)
    optimized_model = onnx_ir.to_proto(ir_model)

    q_after = sum(
        1 for n in optimized_model.graph.node if n.op_type == "QuantizeLinear"
    )
    return q_before - q_after, optimized_model
