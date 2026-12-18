# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

"""ONNX-ir related utility functions"""

import itertools
import os
import tempfile
import uuid
from typing import Collection, Dict, List, Optional, Tuple

import numpy as np
import onnx
import onnx_ir

from aimet_onnx.common.onnx._utils import _iterate_graphs_recursive_ir

#: ONNX QDQ node types. Unlike ``QcQuantizeOp`` these come in pairs, so removing
#: them takes a use-redirect per node rather than a single output->input map.
_ONNX_QDQ_TYPES = frozenset(("QuantizeLinear", "DequantizeLinear"))


def has_declared_types(model: onnx_ir.Model, *, shapes: bool) -> bool:
    """
    Whether every tensor of ``model``, in its graph and every subgraph, declares a dtype and,
    if ``shapes`` is set, a shape, as a dynamo export of an LLM does.

    Callers skip shape inference on such a model and use the declared types as they are.
    Inference would be slow: ONNX infers each If branch with a copy of its whole outer scope,
    so it costs (number of Ifs) x (graph size), minutes for an MoE with one If per expert.

    :param model: Model to check
    :param shapes: Whether every tensor must also declare a shape
    """
    for graph in model.graphs():
        values = itertools.chain(
            graph.inputs,
            graph.initializers.values(),
            (value for node in graph for value in node.outputs),
        )
        for value in values:
            # An omitted optional output has no name and no type
            if value.name and (value.dtype is None or (shapes and value.shape is None)):
                return False
    return True


def static_tensor(value: Optional[onnx_ir.Value]) -> Optional[onnx_ir.TensorProtocol]:
    """Return the constant tensor behind ``value``, or None if it is dynamic.

    Covers both forms ConnectedGraph reports as ``is_parm``/``is_const``: a graph
    initializer, and the output of a ``Constant`` node (which is what
    ``do_constant_folding`` exports emit for e.g. RMSNorm gammas).
    """
    if value is None:
        return None
    return onnx_ir.convenience.get_const_tensor(value)


def is_static(value: Optional[onnx_ir.Value]) -> bool:
    """Return True if ``value`` is an initializer or a ``Constant`` node output."""
    return static_tensor(value) is not None


def set_static_tensor(
    value: onnx_ir.Value, array: np.ndarray | onnx_ir.TensorProtocol
) -> None:
    """Replace the constant tensor behind ``value`` with ``array``.

    The write-side mirror of :func:`static_tensor`: it covers the same two forms,
    an initializer and the output of a ``Constant`` node, so a caller that read a
    weight through ``static_tensor`` can write it back without caring which form
    holds it.

    The new tensor is bound to ``value`` (or to its ``Constant`` node); the previous
    tensor object is never written to. ``Model.clone()`` shares tensor objects between
    a model and its clone, so this is what keeps a write to a clone out of the model it
    was cloned from. The flip side: any other Value that held the previous tensor (e.g.
    a ConnectedGraph built on a clone) keeps reading it until it is rebound, see
    :meth:`QuantizationSimModel.set_param_value`.

    Shape and dtype must be preserved. A transform that changes either has
    rewritten the tensor's contract with every consumer (and with the graph's
    ``value_info``), which cannot be expressed by swapping one tensor.

    :param value: The static Value to overwrite.
    :param array: Replacement data, same shape and dtype as the current tensor. A tensor
        (e.g. an ``onnx_ir.LazyTensor``) is stored as is, without being read.
    :raises ValueError: If ``value`` is not static, if shape or dtype differ, or
        if the producing ``Constant`` node carries its data in an attribute form
        other than ``value`` (e.g. ``value_floats``).
    """
    current = static_tensor(value)
    if current is None:
        raise ValueError(
            f"Value '{value.name}' is not static (no initializer and no Constant "
            "producer), so it has no constant tensor to overwrite."
        )

    replacement = (
        array
        if isinstance(array, onnx_ir.TensorProtocol)
        else onnx_ir.tensor(array, name=current.name)
    )
    if tuple(replacement.shape) != tuple(current.shape):
        raise ValueError(
            f"Value '{value.name}': replacement shape {tuple(replacement.shape)} "
            f"differs from the current shape {tuple(current.shape)}."
        )
    if replacement.dtype != current.dtype:
        raise ValueError(
            f"Value '{value.name}': replacement dtype {replacement.dtype} differs "
            f"from the current dtype {current.dtype}. Cast before writing back."
        )

    producer = value.producer()
    if producer is not None and producer.op_type == "Constant":
        # Constant node: the data lives in the node's attribute, not on the Value.
        # get_const_tensor accepts several attribute spellings, but only ``value``
        # holds a tensor; the others are scalar/list forms that a weight never uses.
        attr_name = next(iter(producer.attributes))
        if attr_name != "value":
            raise ValueError(
                f"Constant node '{producer.name}' holds its data in attribute "
                f"'{attr_name}'; only the 'value' (tensor) form can be overwritten."
            )
        producer.attributes["value"] = onnx_ir.AttrTensor("value", replacement)
        # _get_all_constants_ir caches the tensor on const_value; keep it in sync
        # so reads through the Value see the new data too.
        if value.const_value is not None:
            value.const_value = replacement
        return

    value.const_value = replacement


def release_external_tensor(tensor: onnx_ir.TensorProtocol) -> None:
    """Release ``tensor``'s memory-mapped file, if it is an ``onnx_ir.ExternalTensor``.

    The external-data file is reopened and re-mapped lazily if the tensor is ever read
    again, so this is safe to call any time after the last read of ``tensor.numpy()`` a
    caller needs. ``tensor`` itself is never invalidated. Call this after any one-off
    read of a shared ``ExternalTensor`` (e.g. one also held by a long-lived sim model);
    without it, that read leaves its own full-file mmap open on the shared tensor for
    the rest of the process, which adds up fast when done once per weight in a loop.
    A plain ``onnx_ir.Tensor`` (or anything else) is left alone.
    """
    if isinstance(tensor, onnx_ir.ExternalTensor):
        try:
            tensor.release()
        except BufferError:
            # Some other live view (e.g. another copy made from the same tensor) still
            # references the mapping; it is released once that view goes away.
            pass


def materialize_initializer_copy(value: onnx_ir.Value) -> None:
    """Replace ``value.const_value`` with an owned in-memory copy.

    The original tensor object itself is never invalidated, so this is safe to call on
    a value whose tensor is shared with another live model or clone. See
    :func:`release_external_tensor` for why this also releases an ``ExternalTensor``'s
    mmap once the copy is made (e.g. AdaScale's per-block subgraph extraction is what
    first surfaced the leak this guards against). A value that already holds a plain
    ``onnx_ir.Tensor`` (or no tensor at all) is left alone.

    :param value: Initializer Value to materialize, mutated in place.
    """
    tensor = value.const_value
    if tensor is None or isinstance(tensor, onnx_ir.Tensor):
        return
    value.const_value = onnx_ir.tensor(np.array(tensor.numpy()).copy(), name=value.name)
    release_external_tensor(tensor)


def load_to_model(model: onnx_ir.Model) -> None:
    """Materialize every initializer of every graph (including subgraphs) in place.

    A value whose tensor is shared with another live model or clone is unaffected:
    see :func:`materialize_initializer_copy`.

    :param model: Model whose initializers are materialized in place.
    """
    for graph in model.graphs():
        for value in graph.initializers.values():
            materialize_initializer_copy(value)


def to_proto(model: onnx_ir.Model) -> onnx.ModelProto:
    """Return a self-contained ``ModelProto`` for ``model``.

    Clones ``model`` and materializes every initializer of every graph (including
    subgraphs) into memory on the clone before serializing it. The result carries real
    data even when the initializers of ``model`` are ``ExternalTensor`` (memory-mapped),
    and ``model`` itself is not modified.

    :param model: Model to serialize.
    :return: Self-contained ``onnx.ModelProto``.
    """
    clone = model.clone()
    load_to_model(clone)
    return onnx_ir.to_proto(clone)


def own_initializers(
    model: onnx_ir.Model,
    directory: str | None,
    size_threshold_bytes: int = 1024**2,
    weight_names: Optional[Collection[str]] = None,
) -> str | None:
    """Make every initializer of ``model`` (all graphs and subgraphs) owned by the model.

    Always makes a full copy of every initializer, even one ``model`` already owns outright:
    this is a deepcopy of the parameters, not a cheap ownership transfer. Initializers at or
    above ``size_threshold_bytes`` become ``ExternalTensor`` backed by a freshly named file in
    ``directory``. Smaller ones become owned in-memory tensors. If ``directory`` is falsy, a
    new temporary directory is created internally.

    If ``weight_names`` is given, only those initializers are touched; every other initializer
    of ``model`` is left exactly as it was (not even copied).

    :param model: Model whose initializers are rebound in place.
    :param directory: Directory to write the weights file into, or None/empty to use a new
        temporary directory.
    :param size_threshold_bytes: Initializers larger than this are externalized.
    :param weight_names: If given, only externalize initializers (in any graph or subgraph of
        ``model``) with one of these names, leaving every other initializer untouched. Names
        not found, or found but below ``size_threshold_bytes``, are skipped.
    :return: Path of the written weights file, or None if no initializer was externalized.
    """
    if not directory:
        directory = tempfile.mkdtemp(prefix="aimet_sim_weights_")
    filename = f"_aimet_sim_weights_{uuid.uuid4().hex[:8]}.data"
    os.makedirs(directory, exist_ok=True)

    if weight_names is not None:
        names = set(weight_names)
        values = [
            value
            for graph in model.graphs()
            for value in graph.initializers.values()
            if value.name in names
            and value.const_value is not None
            and value.const_value.nbytes >= size_threshold_bytes
        ]
        if not values:
            return None

        external_tensors = onnx_ir.external_data.convert_tensors_to_external(
            [value.const_value for value in values],
            base_dir=directory,
            relative_path=filename,
        )
        for value, external_tensor in zip(values, external_tensors, strict=True):
            value.const_value = external_tensor

        return os.path.join(directory, filename)

    onnx_ir.external_data.unload_from_model(
        model,
        directory,
        filename,
        size_threshold_bytes=size_threshold_bytes,
        max_workers=min(4, os.cpu_count() or 1),
    )

    wrote_file = False
    for graph in model.graphs():
        for value in graph.initializers.values():
            if value.const_value is None:
                continue
            if isinstance(value.const_value, onnx_ir.ExternalTensor):
                wrote_file = True
                continue
            # Small tensors that unload_from_model left behind may be stale
            # TensorProtoTensor objects; give them an owned in-memory copy.
            materialize_initializer_copy(value)

    return os.path.join(directory, filename) if wrote_file else None


def static_shape(value: onnx_ir.Value) -> Optional[Tuple[int, ...]]:
    """Return the concrete shape of a constant value, or None when it has no static shape."""
    shape = value.shape
    if shape is None and value.const_value is not None:
        shape = value.const_value.shape
    return tuple(shape) if shape is not None else None


def float_dtype(value: Optional[onnx_ir.Value]) -> np.dtype:
    """Return the dtype of ``value``, or float32 when ``value`` is None or its type is unknown."""
    if value is None or value.dtype is None:
        return np.float32
    return value.dtype.numpy()


def remove_quantizers(model: onnx_ir.Model) -> None:
    """Remove every quantizer node, rewiring consumers back to the source tensor.

    Covers AIMET's ``QcQuantizeOp`` (via :func:`remove_aimet_quantizers`) and ONNX
    ``QuantizeLinear``/``DequantizeLinear`` pairs, so a quantized graph presents
    the same topology — and the same tensor names — as the float graph it was
    built from.

    :param model: Model to strip, mutated in place.
    """
    remove_aimet_quantizers(model)
    _remove_onnx_qdq(model)


def _remove_onnx_qdq(model: onnx_ir.Model) -> None:
    """Collapse ``QuantizeLinear``/``DequantizeLinear`` pass-throughs in place."""
    _remove_passthrough_nodes(
        [node for node in model.graph if node.op_type in _ONNX_QDQ_TYPES]
    )


def remove_aimet_quantizers(model: onnx_ir.Model):
    """Remove AIMET ``QcQuantizeOp`` nodes, rewiring consumers to the source tensor."""
    _remove_passthrough_nodes(
        [
            node
            for graph in _iterate_graphs_recursive_ir(model.graph)
            for node in graph
            if node.op_type == "QcQuantizeOp"
        ]
    )


def _remove_passthrough_nodes(nodes: list[onnx_ir.Node]) -> None:
    """Delete single-in/single-out ``nodes``, redirecting their uses to input 0.

    A graph output produced by a pass-through must be re-pointed at the source
    ``Value``, not merely renamed to match it. Renaming leaves ``graph.outputs``
    holding the deleted node's Value, which makes the real producer's output an
    unused, non-output tensor — so the whole graph reads as dead code to any
    later IR pass. It survives an immediate ``to_proto`` (which matches tensors
    by name) and nothing else.

    Because the source Value may carry no declared type or shape while the
    pass-through's output does, the annotation is copied across before the
    re-point; ``onnx.checker`` requires a type on every graph output.
    """
    passthroughs = [
        node
        for node in nodes
        if len(node.outputs) == 1 and node.inputs and node.inputs[0] is not None
    ]

    for node in passthroughs:
        source, produced = node.inputs[0], node.outputs[0]
        if produced.is_graph_output():
            if source.type is None:
                source.type = produced.type
            if source.shape is None:
                source.shape = produced.shape
        # Nodes are visited in graph order, so a chain (QuantizeLinear ->
        # DequantizeLinear) has already had its head redirected and `source` is
        # the true origin by the time the tail is processed.
        onnx_ir.convenience.replace_all_uses_with(
            produced, source, replace_graph_outputs=True
        )

    for node in passthroughs:
        # safe=True detaches the node from its inputs' user lists; without it the
        # node keeps counting as a consumer after removal. Remove from the node's
        # own graph so nodes inside a subgraph are handled.
        node.graph.remove(node, safe=True)


def get_constant_singleton_value(
    value: onnx_ir.Value | onnx_ir.Attr | None,
) -> float | None:
    """Get the constant singleton value from an ONNX IR Value, if it exists.

    Args:
        value: The ONNX IR Value to extract the constant from.
    Returns:
        The constant singleton value as a float, or None if not found.
    """
    numpy_value = get_constant_or_attribute_value(value)

    if numpy_value is None or numpy_value.size != 1:
        return None

    return numpy_value.flatten()[0].item()


def get_constant_as_array(value: onnx_ir.Value | None) -> np.ndarray | None:
    """Get the constant singleton value from an ONNX IR Value, if it exists.

    Args:
        value: The ONNX IR Value to extract the constant from.
    Returns:
        The constant singleton value as a float, or None if not found.
    """
    const_value = static_tensor(value)
    if const_value is None:
        return None

    return const_value.numpy()


def get_constant_or_attribute_value(
    value: onnx_ir.Value | onnx_ir.Attr | None,
) -> None | np.ndarray:
    """Get the constant value from an ONNX IR Value or Attr, if it exists."""
    if value is None:
        return None
    if isinstance(value, onnx_ir.Value):
        return get_constant_as_array(value)
    if isinstance(value, onnx_ir.Attr):
        return np.asarray(value.value)
    raise RuntimeError(f"Received unexpected type for value: {type(value)}")


def make_dummy_input(
    model: onnx_ir.Model, dynamic_size: int = 1
) -> Dict[str, np.ndarray]:
    """Return a random array for every graph input of ``model``, of its declared dtype and shape.

    :param model: Model to create an input for
    :param dynamic_size: Size of symbolic dimensions. A dimension with neither a size nor a
        symbol gets size 0
    :return: Dictionary of input name to array
    """
    inputs = {}
    for value in model.graph.inputs:
        shape = [
            dim if isinstance(dim, int) else dynamic_size if dim.value else 0
            for dim in (value.shape or ())
        ]
        inputs[value.name] = np.array(np.random.randn(*shape)).astype(
            value.dtype.numpy()
        )
    return inputs


def unique_name(base: str, existing: set[str]) -> str:
    """Generate a unique name based on the provided base that does not exist in the existing set."""
    if base not in existing:
        return base
    i = 1
    while f"{base}_{i}" in existing:
        i += 1
    return f"{base}_{i}"


def get_upstream_cast_type(value: onnx_ir.Value) -> int | None:
    """Return the ``to`` attribute of an upstream Cast producer, if any"""
    producer = value.producer()
    if producer is None or producer.op_type != "Cast" or producer.domain != "":
        return None
    to_attr = producer.attributes.get("to")
    return to_attr.as_int() if to_attr is not None else None


def _has_transposed_b(node: onnx_ir.Node) -> bool:
    """Return True for a ``Gemm`` with ``transB=1`` (stored weight is ``[out, in]``)."""
    if node.op_type != "Gemm":
        return False
    attr = node.attributes.get("transB")
    return bool(attr.as_int()) if attr is not None else False


def get_weight_value(node: onnx_ir.Node) -> Tuple[Optional[onnx_ir.Value], bool]:
    """Return ``(weight_value, is_transposed)`` for a MatMul/Gemm/Conv node.

    Handles two patterns:

    * Direct:   W (static) -> MatMul/Gemm/Conv
    * Indirect: W (static) -> Transpose -> MatMul

    Only :data:`WEIGHT_INDEX` is considered, matching the ONNX convention for all
    three op types (and ConnectedGraph's own ``WEIGHT_INDEX``). Scanning every
    input instead would report a ``Gemm``'s static bias, or a constant left-hand
    operand, as the weight.

    :param node: A MatMul, Gemm, or Conv node.
    :return: ``(weight_value, is_transposed)``. ``weight_value`` is None when the
        node has no static weight (e.g. a dynamic attention MatMul).
        ``is_transposed`` is True when the stored tensor is ``[out, in]`` —
        either a ``Gemm`` with ``transB=1``, or a weight reaching a MatMul
        through a ``Transpose``.
    """
    if len(node.inputs) <= 1:
        return None, False
    weight = node.inputs[1]

    if is_static(weight):
        return weight, _has_transposed_b(node)

    # W -> Transpose -> MatMul. The Transpose lands on WEIGHT_INDEX as well, so
    # the pre-transpose tensor is what carries the values. Restricted to
    # MatMul/Gemm: a Conv weight is [out, in, *kernel], for which "transposed"
    # is not the [out, in] layout the flag denotes.
    if node.op_type not in ("MatMul", "Gemm"):
        return None, False
    producer = weight.producer() if weight is not None else None
    if producer is not None and producer.op_type == "Transpose":
        for transpose_inp in producer.inputs:
            if is_static(transpose_inp):
                return transpose_inp, True
    return None, False


def get_constant_value(value: Optional[onnx_ir.Value]) -> Optional[onnx_ir.Value]:
    """
    Propagates through Identity ops to find a the upstream value tensor
    if it is static. Behaviorally similar to ``ParamUtils.get_param``.

    :param value: onnx_ir value to search upwards from
    """
    if value is None:
        return None
    # Propagate through all Identities
    while value.producer() and value.producer().op_type == "Identity":
        value = value.producer().inputs[0]
    if is_static(value):
        return value
    return None


def get_value_shape(value: Optional[onnx_ir.Value]) -> Optional[list]:
    """
    Returns the shape of ``value`` from its declared type, or from the tensor itself if it is
    a constant.

    :param value: the value to get the shape of
    :return: Shape with each dim as an int, a symbolic dim name, or None if the dim is
        unknown. None if ``value`` or its shape is unknown.
    """
    if value is None:
        return None

    if value.shape is not None:
        return [
            dim.value if isinstance(dim, onnx_ir.SymbolicDim) else dim
            for dim in value.shape
        ]

    constant_value = get_constant_value(value)
    tensor = static_tensor(constant_value) if constant_value is not None else None
    return list(tensor.shape) if tensor is not None else None


def outer_scope_values(node: onnx_ir.Node, graph: onnx_ir.Graph) -> List[onnx_ir.Value]:
    """
    Values of ``graph`` that the subgraph attributes of ``node`` (Scan/Loop/If bodies)
    read by name, including through nested bodies. They are inputs of ``node`` even though
    ``node.inputs`` omits them.
    """
    return [
        inp
        for subgraph in _subgraphs(node)
        for inner in onnx_ir.traversal.RecursiveGraphIterator(subgraph)
        for inp in inner.inputs
        if inp is not None and inp.graph is graph
    ]


def body_initializers(node: onnx_ir.Node) -> List[str]:
    """Names of the initializers declared in the subgraph attributes of ``node``
    (Scan/Loop/If bodies), including nested bodies."""
    names = []
    for subgraph in _subgraphs(node):
        names.extend(subgraph.initializers)
        # The iterator visits the nodes of nested bodies too
        for inner in onnx_ir.traversal.RecursiveGraphIterator(subgraph):
            for nested in _subgraphs(inner):
                names.extend(nested.initializers)
    return names


def _subgraphs(node: onnx_ir.Node) -> List[onnx_ir.Graph]:
    subgraphs = []
    for attr in node.attributes.values():
        if attr.type == onnx_ir.AttributeType.GRAPH:
            subgraphs.append(attr.as_graph())
        elif attr.type == onnx_ir.AttributeType.GRAPHS:
            subgraphs.extend(attr.as_graphs())
    return subgraphs


def walk_back(
    graph: onnx_ir.Graph,
    name_to_value: Dict[str, onnx_ir.Value],
    intermediate_tensors: Collection[str],
    output_names: Collection[str],
) -> Tuple[List[str], List[str]]:
    """
    Walk back from ``output_names`` with ``intermediate_tensors`` as a barrier.

    :param graph: Graph to walk.
    :param name_to_value: Value mapping of ``graph``.
    :param intermediate_tensors: Names the walk stops at.
    :param output_names: Names to walk back from.
    :return: ``(required, initializers)``: the names the subgraph needs as inputs (the
        barrier names it reaches plus any graph input it reaches), and the names of the
        initializers it reads, including those declared in the bodies of the nodes it walks.
    """
    declared = {name_to_value[n] for n in intermediate_tensors if n in name_to_value}
    visited_values = set(declared)
    visited_nodes = set()
    stack = [name_to_value[n] for n in output_names if n in name_to_value]
    required: set[str] = set()
    initializers: set[str] = set()
    seen = set(intermediate_tensors)

    while stack:
        value = stack.pop()
        if value in declared:
            required.add(value.name)
        if value in visited_values:
            continue
        visited_values.add(value)
        producer = value.producer()
        if producer is None:
            if value.is_initializer():
                initializers.add(value.name)
            elif value.name and value.name not in seen:
                required.add(value.name)
                seen.add(value.name)
            continue
        if producer in visited_nodes:
            continue
        visited_nodes.add(producer)
        initializers.update(body_initializers(producer))
        # Control-flow bodies read tensors of this graph by name, not as node inputs
        for inp in [*producer.inputs, *outer_scope_values(producer, graph)]:
            if inp is None:
                continue
            stack.append(inp)

    return list(required), list(initializers)
