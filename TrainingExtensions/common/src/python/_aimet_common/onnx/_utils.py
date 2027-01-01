# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause


"""Collection of onnx-related util functions that can be shared across aimet-onnx and aimet-torch"""

# pylint: disable=no-member, import-error

from collections import deque, defaultdict
import functools
import itertools
import logging
from typing import (
    Iterable,
    Optional,
    Sequence,
    Dict,
    List,
    Tuple,
    Union,
    Mapping,
    Set,
)
import math

import os
import tempfile

import ml_dtypes
import numpy as np
import onnx
from onnx import ModelProto, NodeProto, TensorProto
from onnx.numpy_helper import from_array
from onnx.external_data_helper import (
    load_external_data_for_tensor,
    uses_external_data,
    _get_all_tensors,
)
from onnx.defs import OpSchema
from onnxscript import version_converter
import onnx_ir

from . import opset10, opset13, opset19, opset21, opset23, opset25
from ..utils import AimetLogger

__all__ = [
    "_ParamUtils",
    "_add_onnx_qdq_nodes",
    "_add_onnx_qdq_nodes_ir",
    "_convert_version",
    "_convert_version_ir",
    "_convert_version_with_external_weights",
    "_derive_const_rescale_op_output_encodings",
    "_derive_data_movement_op_encodings",
    "_derive_data_movement_op_encodings_ir",
    "_all_op_schemas",
    "_finalize_graph_changes",
    "_get_all_constants",
    "_get_all_constants_ir",
    "_get_effective_encoding",
    "_get_node_attribute",
    "_is_grid_equivariant_op",
    "_is_grid_preserving_op",
    "_is_htp_interpolation_op",
    "_is_metadata_op",
    "_iterate_graph_nodes_recursive",
    "_iterate_graphs_recursive",
    "_iterate_graphs_recursive_ir",
    "_onnx_to_qnn_ir",
    "_remove_onnx_qdq_nodes",
    "contains_tensor_type",
    "to_array",
    "to_array_ir",
]


logger = AimetLogger.get_area_logger(AimetLogger.LogAreas.Utils)


def _add_onnx_qdq_node(
    model: ModelProto,
    input_name: str,
    output_name: str,
    node_name_prefix: str,
    encodings: dict,
    float_type: np.dtype,
    onnx_opset: int,
    prequantize_constants: bool,
    base_dir: str = "",
):
    """
    Add onnx::QuantizeLinear and/or onnx::DequantizeLinear as below

     -------> onnx::QuantizeLinear -------------> onnx::DequantizeLinear ----->
    (input)                        (input_q)                             (output)


    except for int32 bias encoding, for which we take alternative representation as below
    since onnx::QuantizeLinear doesn't allow int32 outputs.

    -------------> onnx::DequantizeLinear ----->
    (bias_q)                             (bias_qdq)

    """
    return _add_onnx_qdq_nodes(
        model,
        [input_name],
        [output_name],
        [node_name_prefix],
        [encodings],
        [float_type],
        onnx_opset,
        prequantize_constants,
        base_dir=base_dir,
    )


def _add_onnx_qdq_nodes(
    model: onnx.ModelProto,
    input_names: Iterable[str],
    output_names: Iterable[str],
    node_name_prefixes: Iterable[str],
    encodings: Iterable[dict],
    float_types: Iterable[np.dtype],
    onnx_opset: int,
    prequantize_constants: bool,
    base_dir: str = "",
    include_if: bool = True,
):
    """
    Add onnx::QuantizeLinear and/or onnx::DequantizeLinear as below

     -------> onnx::QuantizeLinear -------------> onnx::DequantizeLinear ----->
    (input)                        (input_q)                             (output)


    except for int32 bias encodings, for which we take alternative representation as below
    since onnx::QuantizeLinear doesn't allow int32 outputs.

    -------------> onnx::DequantizeLinear ----->
    (bias_q)                             (bias_qdq)

    """

    ir_model = onnx_ir.from_proto(model)
    if base_dir:
        onnx_ir.external_data.set_base_dir(ir_model.graph, base_dir)

    ir_model = _add_onnx_qdq_nodes_ir(
        ir_model,
        input_names,
        output_names,
        node_name_prefixes,
        encodings,
        float_types,
        onnx_opset,
        prequantize_constants,
        include_if=include_if,
    )

    return onnx_ir.to_proto(ir_model)


def _add_onnx_qdq_nodes_ir(
    ir_model: onnx_ir.Model,
    input_names: Iterable[str],
    output_names: Iterable[str],
    node_name_prefixes: Iterable[str],
    encodings: Iterable[dict],
    float_types: Iterable[np.dtype],
    onnx_opset: int,
    prequantize_constants: bool,
    include_if: bool = True,
) -> onnx_ir.Model:
    """
    IR-native core of :func:`_add_onnx_qdq_nodes`. Accepts, mutates, and returns an
    ``onnx_ir.Model``.
    """
    if onnx_opset < 10:
        raise RuntimeError(
            f"ONNX opset {onnx_opset} cannot represent QuantizeLinear and DequantizeLinear nodes. "
            "So not able to export model as ONNX QDQ graph"
        )

    if onnx_opset < 13:
        opset = opset10
    elif onnx_opset < 19:
        opset = opset13
    elif onnx_opset < 21:
        opset = opset19
    elif onnx_opset < 23:
        opset = opset21
    elif onnx_opset < 25:
        opset = opset23
    else:
        opset = opset25

    constants = _get_all_constants_ir(ir_model.graph)
    # New nodes and tensors, keyed by the index of the graph that defines their input
    nodes_to_add = defaultdict(list)
    tensors_to_add = defaultdict(list)
    tensors_to_remove = defaultdict(dict)
    inputs_to_rename = defaultdict(dict)
    graphs = list(_iterate_graphs_recursive_ir(ir_model.graph, include_if=include_if))
    scope = {
        name: i
        for i, graph in enumerate(graphs)
        for name in itertools.chain(
            (inp.name for inp in graph.inputs),
            (name for name in graph.initializers),
            (out.name for node in graph for out in node.outputs),
        )
    }
    value_maps = [
        onnx_ir.convenience.create_value_mapping(graph, include_subgraphs=False)
        for graph in graphs
    ]

    for input_name, output_name, node_name_prefix, encoding, float_type in zip(
        input_names, output_names, node_name_prefixes, encodings, float_types
    ):
        graph_idx = scope.get(input_name, 0)
        inputs_to_rename[graph_idx][input_name] = output_name
        nodes, tensors = nodes_to_add[graph_idx], tensors_to_add[graph_idx]
        value_map = value_maps[graph_idx]
        output_dtype = encoding["output_dtype"]
        axis = encoding.get("axis", None)

        if input_name in constants:
            const_value = constants[input_name]
            shape = const_value.shape
            if shape is None and const_value.const_value is not None:
                shape = const_value.const_value.shape
            input_shape = list(shape) if shape is not None else None
        else:
            input_shape = None

        encoding = _convert_200_to_210(encoding, input_shape)

        if input_shape is not None:
            # Convert to positive index. Not strictly necessary; just for convenience
            if axis is not None:
                axis = (axis + len(input_shape)) % len(input_shape)

        block_size = encoding.get("block_size", None)
        y_zero_point = encoding.get("y_zero_point", None)
        y_scale = encoding.get("y_scale", None)

        if isinstance(y_scale, (list, float)):
            # Regular quantization encoding
            y_scale = np.array(y_scale).astype(float_type)
            scale_value = onnx_ir.Value(
                name=f"{input_name}_scale",
                const_value=onnx_ir.tensor(y_scale, name=f"{input_name}_scale"),
            )
            tensors.append(scale_value)
            value_map[scale_value.name] = scale_value
        else:
            # Double quantization encoding (e.g. LPBQ, NVFP4)
            #
            #     weight -----> Q -> DQ -> ...
            #    scale_q -> DQ -^----^
            # meta_scale ---^
            (
                scale_q,
                meta_scale,
                meta_zero_point,
                meta_axis,
                meta_block_size,
            ) = _parse_meta_encoding(y_scale, float_type=float_type)

            scale_q_value = onnx_ir.Value(
                name=f"{input_name}_scale_q",
                const_value=onnx_ir.tensor(scale_q, name=f"{input_name}_scale_q"),
            )
            meta_scale_value = onnx_ir.Value(
                name=f"{input_name}_meta_scale",
                const_value=onnx_ir.tensor(meta_scale, name=f"{input_name}_meta_scale"),
            )
            meta_zero_point_value = onnx_ir.Value(
                name=f"{input_name}_meta_zero_point",
                const_value=onnx_ir.tensor(
                    meta_zero_point, name=f"{input_name}_meta_zero_point"
                ),
            )
            tensors.extend([scale_q_value, meta_scale_value, meta_zero_point_value])
            for value in (scale_q_value, meta_scale_value, meta_zero_point_value):
                value_map[value.name] = value

            scale_value = onnx_ir.Value(name=f"{input_name}_scale")
            nodes.append(
                opset.DequantizeLinear.make_node(
                    name=f"{node_name_prefix}_scale_dq",
                    inputs=[
                        scale_q_value,
                        meta_scale_value,
                        meta_zero_point_value,
                    ],
                    output=scale_value,
                    dtype=_np_dtype_to_str(scale_q.dtype),
                    axis=meta_axis,
                    block_size=meta_block_size,
                )
            )
            value_map[scale_value.name] = scale_value
            y_scale = to_array_ir(
                _dequantize_const_ir(
                    scale_q_value,
                    "",
                    meta_scale,
                    meta_zero_point,
                    axis=meta_axis,
                    block_size=meta_block_size,
                    output_dtype="float32",
                    per_block_int_scale=None,
                )
            )

        if y_zero_point is not None:
            y_zero_point = np.array(y_zero_point, dtype=np.int64)
        else:
            y_zero_point = np.zeros(y_scale.shape, dtype=np.int64)

        zero_point_value = opset.DequantizeLinear.make_zero_point(
            y_zero_point, dtype=output_dtype, name=f"{input_name}_zero_point"
        )
        tensors.append(zero_point_value)
        value_map[zero_point_value.name] = zero_point_value

        input_q = None
        if prequantize_constants or output_dtype in ("int32", "uint32"):
            const = constants.get(input_name)
            if const is not None:
                input_q = _quantize_const(
                    const,
                    f"{input_name}_q",
                    y_scale,
                    y_zero_point,
                    axis,
                    block_size,
                    output_dtype,
                    per_block_int_scale=None,
                    opset=opset,
                )

        if input_q is not None:
            output_value = onnx_ir.Value(name=output_name)
            nodes.append(
                opset.DequantizeLinear.make_node(
                    name=f"{node_name_prefix}_dq",
                    inputs=[
                        input_q,
                        scale_value,
                        zero_point_value,
                    ],
                    output=output_value,
                    dtype=output_dtype,
                    axis=axis,
                    block_size=block_size,
                )
            )
            tensors_to_remove[graph_idx][input_name] = True
            tensors.append(input_q)
            value_map[input_q.name] = input_q
            value_map[output_value.name] = output_value

        else:
            input_value = value_map.get(input_name)
            if input_value is None:
                input_value = onnx_ir.Value(name=input_name)
                value_map[input_name] = input_value
            input_q_value = onnx_ir.Value(name=f"{input_name}_q")
            output_value = onnx_ir.Value(name=output_name)
            nodes.extend(
                [
                    opset.QuantizeLinear.make_node(
                        name=f"{node_name_prefix}_q",
                        inputs=[
                            input_value,
                            scale_value,
                            zero_point_value,
                        ],
                        output=input_q_value,
                        dtype=output_dtype,
                        axis=axis,
                        block_size=block_size,
                    ),
                    opset.DequantizeLinear.make_node(
                        name=f"{node_name_prefix}_dq",
                        inputs=[
                            input_q_value,
                            scale_value,
                            zero_point_value,
                        ],
                        output=output_value,
                        dtype=output_dtype,
                        axis=axis,
                        block_size=block_size,
                    ),
                ]
            )
            value_map[input_q_value.name] = input_q_value
            value_map[output_value.name] = output_value

    # Innermost bodies first: a parent's sort must see its bodies' final outer-scope reads
    # (e.g. X -> X_qdq).
    for i, graph in reversed(list(enumerate(graphs))):
        original_values = onnx_ir.convenience.create_value_mapping(
            graph, include_subgraphs=False
        )
        value_map = value_maps[i]

        ir_tensors = tensors_to_add[i]
        ir_nodes = nodes_to_add[i]

        input_replacements = [
            (original_values[old_name], value_map[new_name])
            for old_name, new_name in inputs_to_rename[i].items()
        ]

        # Must run before the RemoveUnusedNodesPass call below: a QDQ chain
        # targeting a graph output has no consumers until this swaps it onto
        # the output slot.
        _restore_graph_output_names(graph)
        _finalize_graph_changes(
            graph, ir_nodes, input_replacements, ir_tensors, tensors_to_remove[i]
        )
    # Remove unused constant nodes. Initializers removed separately above as RemoveUnusedNodesPass doesn't
    # remove initializers in subgraphs.
    onnx_ir.passes.common.RemoveUnusedNodesPass()(ir_model)

    # QDQ nodes may introduce data types (e.g. int2, float4e2m1) that require a newer IR version
    # than the model declares, since onnx version conversion only bumps the opset, not the IR
    # version. Raise the IR version to the minimum required by the model's opsets.
    min_ir_version = onnx.helper.find_min_ir_version_for(
        [
            onnx.helper.make_opsetid(domain, version)
            for domain, version in ir_model.opset_imports.items()
        ],
        ignore_unknown=True,
    )
    ir_model.ir_version = max(ir_model.ir_version, min_ir_version)

    return ir_model


def _convert_200_to_210(encoding: dict, input_shape: Sequence[int] | None):
    """
    Convert v2.0.0 LPBQ encoding to v2.1.0
    """
    if "per_block_int_scale" not in encoding:
        return encoding

    scale_q = encoding.pop("per_block_int_scale")
    meta_scale = encoding.pop("per_channel_float_scale")
    block_axis = encoding["axis"]

    channel_axis = block_axis - 1  # Assume channel_axis = block_axis - 1 by default

    if input_shape is not None:
        # Convert to positive index
        channel_axis = (channel_axis + len(input_shape)) % len(input_shape)

        non_singleton_axes = tuple(i for i, dim in enumerate(input_shape) if dim != 1)

        if len(non_singleton_axes) > 2 or (
            len(non_singleton_axes) == 2 and block_axis not in non_singleton_axes
        ):
            raise RuntimeError(
                "When exported to onnx QDQ, LPBQ can be only applied to tensors with "
                "at most two non-singleton dimensions, "
                "each representing channel and block axes. "
                f"Got input with shape {input_shape} and block axis {block_axis}"
            )

        try:
            # The non-singleton axis which isn't block axis (if any) is channel axis
            channel_axis = next(i for i in non_singleton_axes if i != block_axis)
        except StopIteration:
            pass

    return {
        **encoding,
        "y_scale": {
            "x": scale_q,
            "x_scale": np.array(meta_scale).flatten().tolist(),
            "axis": channel_axis,
        },
    }


@functools.lru_cache(maxsize=1)
def _is_onnx_118_or_lower():
    from packaging import version

    return version.parse(onnx.__version__) < version.parse("1.19.0")


def _str_to_np_dtype(dtype_str: str) -> np.dtype:
    """
    Convert dtype string to np.dtype
    """
    supported_dtypes: Mapping[str, onnx_ir.DataType]
    supported_dtypes = opset25.DequantizeLinear.SUPPORTED_DTYPES

    try:
        tensor_dtype = supported_dtypes[dtype_str]
    except KeyError as e:
        raise ValueError(
            f"Unsupported dtype: {dtype_str}. "
            f"Supported dtypes: {list(supported_dtypes.keys())}"
        ) from e

    if _is_onnx_118_or_lower() and tensor_dtype in (
        onnx_ir.DataType.BFLOAT16,
        onnx_ir.DataType.FLOAT8E4M3FN,
        onnx_ir.DataType.FLOAT8E4M3FNUZ,
        onnx_ir.DataType.FLOAT8E5M2,
        onnx_ir.DataType.FLOAT8E5M2FNUZ,
        onnx_ir.DataType.UINT4,
        onnx_ir.DataType.INT4,
        onnx_ir.DataType.FLOAT4E2M1,
    ):
        raise RuntimeError(
            f"Expected onnx>=1.19.0, but got onnx=={onnx.__version__}. "
            f"Tried to convert onnx data type {dtype_str.upper()} to np.dtype, but "
            "older versions of onnx doesn't properly support converting BFLOAT16, FLOAT8, "
            "FLOAT4, or [U]INT4 tensors to numpy tensors. Please upgrade to onnx>=1.19.0. "
            "For more information, see https://github.com/onnx/onnx/issues/6605"
        )

    return onnx.helper.tensor_dtype_to_np_dtype(tensor_dtype)


def _np_dtype_to_str(np_dtype: np.dtype) -> str:
    """
    Convert np.dtype to dtype string
    """
    tensor_dtype: onnx.TensorProto.DataType = onnx.helper.np_dtype_to_tensor_dtype(
        np_dtype
    )
    _, dtype_str = onnx.helper.tensor_dtype_to_string(tensor_dtype).split(".")
    return dtype_str.lower()


def _parse_meta_encoding(
    meta_encoding: dict,
    float_type: np.dtype = np.float32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, Optional[int], Optional[int]]:
    """
    Parse double quantization meta encoding.

    |     key      |               description              | mandatory |
    |--------------|----------------------------------------|-----------|
    | x            | quantized scale                        | true      |
    | x_scale      | float scale for quantized scale        | true      |
    | x_zero_point | zero point for quantized scale         | false     |
    | input_dtype  | dtype of x. mandatory if x is float4/8 | false     |
    | axis         | axis for quantized scale               | false     |
    | block_size   | block size for quantized scale         | false     |


    Returns:
        y_scale (np.ndarray): quantized scale dequantized to float32
        scale_q (np.ndarray): quantized scale
        meta_scale (np.ndarray): float scale for quantized scale
        meta_zero_point (np.ndarray): zero point for quantized scale
        meta_axis (Optional[int]): axis for quantized scale
        meta_block_size (Optional[int]): block size for quantized scale
    """
    scale_q = np.array(meta_encoding["x"])
    meta_scale = np.array(meta_encoding["x_scale"], dtype=float_type)

    if scale_q.dtype.kind in ("u", "i"):
        scale_q_min = np.min(scale_q)
        scale_q_max = np.max(scale_q)

        if 0 <= scale_q_min <= scale_q_max < 4:
            dtype = "uint2"
        elif 0 <= scale_q_min <= scale_q_max < 16:
            dtype = "uint4"
        elif 0 <= scale_q_min <= scale_q_max < 256:
            dtype = "uint8"
        elif 0 <= scale_q_min <= scale_q_max < 65536:
            dtype = "uint16"
        elif -2 <= scale_q_min <= scale_q_max < 2:
            dtype = "int2"
        elif -8 <= scale_q_min <= scale_q_max < 8:
            dtype = "int4"
        elif -128 <= scale_q_min <= scale_q_max < 128:
            dtype = "int8"
        elif -32768 <= scale_q_min <= scale_q_max < 32768:
            dtype = "int16"
        else:
            raise RuntimeError(
                f"Invalid quantized scale range: [{scale_q_min}, {scale_q_max}]. "
                "Could not be represented by any of the supported integer types "
                "(int2, int4, int8, int16, uint2, uint4, uint8, uint16)"
            )

        if "input_dtype" in meta_encoding:
            # Super edge case: if the user explicitly specified input_dtype,
            # only honor it as long as the quantized scale can be represented by that dtype.
            target_dtype = meta_encoding["input_dtype"]
            if np.can_cast(dtype, target_dtype):
                dtype = target_dtype
            else:
                raise RuntimeError(
                    f"Quantized scale range [{scale_q_min}, {scale_q_max}] cannot be represented by "
                    f"the specified input_dtype {target_dtype}. "
                    "Please check the provided input for calibration or increase precision of the model."
                )
    else:
        dtype = meta_encoding["input_dtype"]

    scale_q = scale_q.astype(_str_to_np_dtype(dtype))

    if "x_zero_point" in meta_encoding:
        meta_zero_point = np.array(meta_encoding["x_zero_point"], dtype=scale_q.dtype)
    else:
        meta_zero_point = np.zeros(meta_scale.shape, dtype=scale_q.dtype)

    meta_axis = meta_encoding.get("axis", None)
    meta_block_size = meta_encoding.get("block_size", None)

    # Convert to positive index. Not strictly necessary; just for convenience
    if meta_axis is not None:
        if meta_axis < 0:
            meta_axis = (meta_axis + scale_q.ndim) % scale_q.ndim

    return (
        scale_q,
        meta_scale,
        meta_zero_point,
        meta_axis,
        meta_block_size,
    )


def _quantize_const(
    const: onnx_ir.Value,
    name: str,
    y_scale: np.ndarray,
    y_zero_point: np.ndarray,
    axis: Optional[int],
    block_size: Optional[int],
    output_dtype: str,
    per_block_int_scale: Optional[np.ndarray],
    opset,
) -> onnx_ir.Value:
    const = to_array_ir(const).astype(np.float32)
    # Always quantize in float32
    y_scale = y_scale.astype(np.float32)

    if per_block_int_scale is not None:
        block_axis = axis
        channel_axis = 0 if block_axis in (1, -1) else 1
        y_scale = y_scale.reshape(
            *(-1 if axis == channel_axis else 1 for axis in range(const.ndim))
        )
        y_scale = (y_scale * per_block_int_scale).astype(np.float32)

    y_scale = _broadcast(y_scale, const.ndim, axis=axis, block_size=block_size)
    y_zero_point = (
        _broadcast(y_zero_point, const.ndim, axis=axis, block_size=block_size)
        if y_zero_point is not None
        else np.zeros(y_scale.shape, dtype=np.int32)
    )

    y_scale = y_scale.astype(np.float32)
    if np.any(y_scale == 0.0):
        raise RuntimeError(
            f"y_scale for constant {name} contains zero entries "
            f"(count={int(np.sum(y_scale == 0.0))}/{y_scale.size}); "
            "cannot divide `const` by zero. This usually means an upstream "
            "encoding (weight/input) collapsed to zero. "
            "Please check provided input for calibration or increase precision of the model."
        )
    const_q = const / y_scale

    if "int" in output_dtype:
        unsigned, bitwidth = output_dtype.split("int")
        bitwidth = int(bitwidth)

        if unsigned:
            clip_min = 0
            clip_max = 2**bitwidth - 1
        else:
            clip_min = -(2 ** (bitwidth - 1))
            clip_max = -clip_min - 1

        # QuantizeLinear rounds the quotient before adding the zero point.
        const_q = (const_q.round() + y_zero_point).clip(clip_min, clip_max)
    else:
        const_q = const_q + y_zero_point

    return opset.DequantizeLinear.make_arr(const_q, dtype=output_dtype, name=name)


def _dequantize_const(
    const_q: TensorProto,
    name: str,
    y_scale: np.ndarray,
    y_zero_point: np.ndarray,
    axis: Optional[int],
    block_size: Optional[int],
    output_dtype: str,
    per_block_int_scale: Optional[np.ndarray],
    base_dir: str = "",
) -> TensorProto:
    if output_dtype == "bfloat16":
        raise RuntimeError(f"Unsupported data type: {output_dtype}")

    const_q = to_array(const_q, base_dir=base_dir)
    # Always dequantize in float32
    y_scale = y_scale.astype(np.float32)

    if per_block_int_scale is not None:
        block_axis = axis
        channel_axis = 0 if block_axis in (1, -1) else 1
        y_scale = y_scale.reshape(
            *(-1 if axis == channel_axis else 1 for axis in range(const_q.ndim))
        )
        y_scale = (y_scale * per_block_int_scale).astype(np.float32)

    y_scale = _broadcast(y_scale, const_q.ndim, axis=axis, block_size=block_size)
    y_zero_point = (
        _broadcast(y_zero_point, const_q.ndim, axis=axis, block_size=block_size)
        if y_zero_point is not None
        else np.zeros(y_scale.shape, dtype=np.int32)
    )

    const_q = const_q.astype(np.int64)
    y_scale = y_scale.astype(np.float32)
    y_zero_point = y_zero_point.astype(np.int64)

    const_dq = (const_q - y_zero_point) * y_scale
    return from_array(const_dq.astype(output_dtype), name=name)


def _dequantize_const_ir(
    const_q: onnx_ir.Value,
    name: str,
    y_scale: np.ndarray,
    y_zero_point: np.ndarray,
    axis: Optional[int],
    block_size: Optional[int],
    output_dtype: str,
    per_block_int_scale: Optional[np.ndarray],
) -> onnx_ir.Value:
    if output_dtype == "bfloat16":
        raise RuntimeError(f"Unsupported data type: {output_dtype}")

    const_q = to_array_ir(const_q)
    # Always dequantize in float32
    y_scale = y_scale.astype(np.float32)

    if per_block_int_scale is not None:
        block_axis = axis
        channel_axis = 0 if block_axis in (1, -1) else 1
        y_scale = y_scale.reshape(
            *(-1 if axis == channel_axis else 1 for axis in range(const_q.ndim))
        )
        y_scale = (y_scale * per_block_int_scale).astype(np.float32)

    y_scale = _broadcast(y_scale, const_q.ndim, axis=axis, block_size=block_size)
    y_zero_point = (
        _broadcast(y_zero_point, const_q.ndim, axis=axis, block_size=block_size)
        if y_zero_point is not None
        else np.zeros(y_scale.shape, dtype=np.int32)
    )

    const_q = const_q.astype(np.int64)
    y_scale = y_scale.astype(np.float32)
    y_zero_point = y_zero_point.astype(np.int64)

    const_dq = (const_q - y_zero_point) * y_scale
    tensor = onnx_ir.tensor(const_dq.astype(output_dtype), name=name)
    return onnx_ir.Value(name=name, const_value=tensor)


def _broadcast(
    x: np.ndarray, ndim: int, axis: Optional[int], block_size: Optional[int]
) -> np.ndarray:
    if axis is None:
        return x

    axis = (ndim + axis) % ndim  # Make positive
    if block_size is None:
        channel_axis = axis
        broadcast_shape = tuple(
            -1 if axis == channel_axis else 1 for axis in range(ndim)
        )
        x = x.reshape(broadcast_shape)
    else:
        block_axis = axis
        x = x.repeat(block_size, axis=block_axis)

    return x


def _finalize_graph_changes(
    graph: onnx_ir.Graph,
    nodes_to_add: List[onnx_ir.Node],
    inputs_to_replace: Iterable[Tuple[onnx_ir.Value, onnx_ir.Value]],
    tensors_to_add: List[onnx_ir.Value],
    tensors_to_remove: Dict[str, bool],
) -> None:
    """Insert nodes and initializers, redirect inputs, and remove unused objects."""
    inserted_node_ids = {id(node) for node in nodes_to_add}

    for name in tensors_to_remove:
        if name in graph.initializers:
            del graph.initializers[name]

    for value in tensors_to_add:
        graph.register_initializer(value)

    for node in nodes_to_add:
        graph.append(node)

    # Redirect existing consumers while preserving inserted-node inputs.
    for old_value, new_value in inputs_to_replace:
        for consumer, index in list(old_value.uses()):
            if id(consumer) not in inserted_node_ids:
                consumer.replace_input_with(index, new_value)
    graph.sort()


def _restore_graph_output_names(graph: onnx_ir.Graph) -> None:
    """
    Give the original graph-output names back to the tensors that now carry those values.

    A graph output has no consumers, so :func:`_add_onnx_qdq_nodes` cannot rewire it and its
    QDQ chain is left dangling, leaving the model returning the *unquantized* value. Swap the
    names so the DequantizeLinear output carries the original graph-output name::

        ORIGINAL MODEL:
          ... -> last_node -------------->
                            (out)

        ONNX QDQ (BEFORE RENAMING):
          ... -> last_node --------------> Q ---------> DQ -------------->
                            (out)             (out_q)      (out_updated)

        ONNX QDQ (AFTER RENAMING):
          ... -> last_node --------------> Q ---------> DQ -------------->
                            (out_updated)     (out_q)      (out)

    Called by :func:`_add_onnx_qdq_nodes` itself, so callers never observe the dangling state.
    Graph outputs that were not quantized are left untouched. Control-flow body outputs are restored too.
    """

    for graph_output in list(graph.outputs):
        last_node = graph_output.producer()
        if last_node is None:
            continue

        q_node = None
        for use_node, _use_idx in graph_output.uses():
            if use_node.op_type == "QuantizeLinear":
                q_node = use_node
                break
        if q_node is None:
            continue

        q_out = q_node.outputs[0]
        dq_node = None
        for use_node, _use_idx in q_out.uses():
            if use_node.op_type == "DequantizeLinear":
                dq_node = use_node
                break
        if dq_node is None:
            continue

        dq_out = dq_node.outputs[0]

        if dq_out.type is None:
            dq_out.type = graph_output.type
        if dq_out.shape is None:
            dq_out.shape = graph_output.shape

        old_output_name = graph_output.name
        old_dq_name = dq_out.name
        onnx_ir.convenience.rename_values(
            [graph_output, dq_out], [old_dq_name, old_output_name]
        )

        # Transfer graph-output membership to dq_out's Value.
        out_idx = list(graph.outputs).index(graph_output)
        graph.outputs[out_idx] = dq_out


class _ParamUtils:
    """Param utilities"""

    @staticmethod
    def get_shape(
        model: ModelProto, node: NodeProto, param_index: int
    ) -> Optional[Sequence[int]]:
        """
        Returns a list of shape for the param specifies
        :param model: ONNX model
        :param node: ONNX node to which the param feeds to
        :param param_index: Index at which param feeds to the ONNX node
        """
        param = _ParamUtils.get_param(model, node, param_index)
        if param:
            return param.dims
        return None

    @staticmethod
    def get_param(
        model: ModelProto, node: NodeProto, param_index: int
    ) -> Optional[TensorProto]:
        """
        Returns the param tensor
        :param model: ONNX model
        :param node: ONNX node to which the param feeds to
        :param param_index: Index at which param feeds to the ONNX node
        """
        if len(node.input) >= param_index + 1:
            param_name = node.input[param_index]
            return _ParamUtils.get_param_by_name(model, param_name)
        return None

    @staticmethod
    def get_param_by_name(model: ModelProto, param_name: str) -> Optional[TensorProto]:
        """
        Returns the param tensor

        :param model: ONNX model
        :param param_name: Name of parameter to retrieve
        """

        def find_param_in_model_initializers(param_name: str, model: ModelProto):
            for param in model.graph.initializer:
                if param.name == param_name:
                    return param
            return None

        def find_param_in_model_constants(param_name: str, model: ModelProto):
            for node in model.graph.node:
                if node.op_type == "Constant" and param_name in node.output:
                    for attribute in node.attribute:
                        if attribute.name == "value":
                            param = attribute.t
                            param.name = param_name
                            return param
                if node.op_type == "Identity" and param_name == node.output[0]:
                    return _ParamUtils.get_param(model, node, 0)
            return None

        param = find_param_in_model_initializers(param_name, model)
        if param is None:
            param = find_param_in_model_constants(param_name, model)
        return param


_all_op_schemas = {schema.name: schema for schema in onnx.defs.get_all_schemas()}


def _is_float_input(op_type: str, i: int) -> bool:
    schema = _all_op_schemas[op_type]

    if (
        len(schema.inputs) > 0
        and schema.inputs[-1].option == OpSchema.FormalParameterOption.Variadic
    ):
        i = min(i, len(schema.inputs) - 1)

    if i >= len(schema.inputs):
        raise ValueError(
            f"Input index {i} is out of range for operator {op_type} with {len(schema.inputs)} inputs"
        )

    input = schema.inputs[i]
    return _is_float(schema, input)


def _is_float_output(op_type: str, i: int) -> bool:
    """
    Returns True if op_type can return float output
    """
    schema = _all_op_schemas[op_type]

    if schema.outputs[-1].option == OpSchema.FormalParameterOption.Variadic:
        i = min(i, len(schema.outputs) - 1)

    if i >= len(schema.outputs):
        raise ValueError(
            f"Output index {i} is out of range for operator {op_type} with {len(schema.outputs)} outputs"
        )

    output = schema.outputs[i]
    return _is_float(schema, output)


def _is_float(schema: OpSchema, tensor_spec: OpSchema.FormalParameter) -> bool:
    type_str = tensor_spec.type_str
    try:
        type_constraint = next(
            type_constraint
            for type_constraint in schema.type_constraints
            if type_constraint.type_param_str == type_str
        )
    except StopIteration:
        type_constraint = None

    if type_constraint:
        allowed_type_strs = type_constraint.allowed_type_strs
    else:
        allowed_type_strs = [type_str]

    return any(
        t in ("tensor(float)", "tensor(double)", "tensor(float16)")
        for t in allowed_type_strs
    )


def _is_grid_preserving_op(op_type: str, domain: str = "") -> bool:
    """
    Returns True if op_type is a grid-preserving op.

    Unary function `f(x1, x2, ..., xn)` is grid-preserving
    if and only if `q(f(x)) == f(q(x))` for arbitrary quantization function `q`.

    Note that grid-preserving ops is a subset of grid-equivariant ops
    defined in `_is_grid_equivariant_op`
    """
    return (domain, op_type) in (
        ("", "Col2Im"),
        ("", "Compress"),
        ("", "DepthToSpace"),
        ("", "Dropout"),
        ("", "Expand"),
        ("", "Flatten"),
        ("", "Gather"),
        ("", "GatherElements"),
        ("", "GatherND"),
        ("", "Identity"),
        ("", "MaxPool"),
        ("", "MaxRoiPool"),
        ("", "NonZero"),
        ("", "Pad"),
        ("", "ReduceMax"),
        ("", "ReduceMin"),
        ("", "Reshape"),
        ("", "Slice"),
        ("", "SpaceToDepth"),
        ("", "Split"),
        ("", "SplitToSequence"),
        ("", "Squeeze"),
        ("", "Tile"),
        ("", "TopK"),
        ("", "Transpose"),
        ("", "Unsqueeze"),
        ("qti_aisw", "BatchToSpace"),
        ("qti_aisw", "SpaceToBatch"),
    )


_CLIPPING_OPS = (
    # domain, op_type
    ("", "Clip"),
    ("", "Max"),
    ("", "Min"),
)

_PADDING_OPS = (
    # domain, op_type
    ("", "Pad"),
)

_SELECTOR_OPS = (
    # domain, op_type
    ("", "Where"),
)

# Cast target dtypes that preserve the quantization grid of the Cast input
#
# NOTE: Propagating an encoding through a Cast places a QDQ on the Cast output,
# whose dtype may differ from the Cast input. The ONNX spec allows QuantizeLinear's
# input to be FLOAT, FLOAT16 or BFLOAT16, and from opset 23 lets the scale dtype
# differ from the input dtype. onnxruntime is stricter: it doesn't implement
# BFLOAT16 input, and it requires the scale dtype to match the input dtype.
# A QDQ derived through a Cast to BFLOAT16, or to FLOAT16 with a float32 scale,
# is therefore valid ONNX but may fail to run in onnxruntime.
_FLOAT_CAST_TYPES = (
    TensorProto.FLOAT,
    TensorProto.FLOAT16,
    TensorProto.BFLOAT16,
)


def _is_float_cast(node: onnx.NodeProto) -> bool:
    """
    Returns True if node is a Cast to a float dtype.

    If x is quantized, QDQ(Cast(QDQ(x))) == Cast(QDQ(x)) for any float target dtype,
    so the Cast output can reuse the input encoding.
    """
    if node.op_type != "Cast" or node.domain != "":
        return False
    return _get_node_attribute(node, "to") in _FLOAT_CAST_TYPES


def _is_float_cast_ir(node: onnx_ir.Node) -> bool:
    """
    Returns True if node is a Cast to a float dtype.

    If x is quantized, QDQ(Cast(QDQ(x))) == Cast(QDQ(x)) for any float target dtype,
    so the Cast output can reuse the input encoding.
    """
    if node.op_type != "Cast" or node.domain != "":
        return False
    to = node.attributes.get("to")
    return (to.as_int() if to is not None else None) in _FLOAT_CAST_TYPES


def _is_grid_equivariant_op(
    op_type: str, domain: str = "", include_unary: bool = True
) -> bool:
    """
    Returns True if op_type is a grid-equivariant op.

    N-ary function `f(x1, x2, ..., xn)` is grid-equivariant
    if and only if `q(f(x1, x2, ..., xn)) == f(q(x1), q(x2), ..., q(xn))`
    for arbitrary quantization function `q`.
    """
    is_grid_preserving_op = include_unary and _is_grid_preserving_op(op_type, domain)

    # Clipping (Clip, Max, and Min) and padding (Pad) ops are deliberately excluded,
    # although they are technically grid-equivariant. This is because these
    # operators can suffer severe accuracy loss when naively tying encodings.
    # For example, given y = Clip(x, -0.1) and x ∈ (-inf, 0.1],
    # tying the encodings of x, y, and -0.1 will severely miscalibrate
    # y's dynamic range as y ∈ (-inf, 0.1] instead of the correct range y ∈ [-0.1, 0.1].
    return is_grid_preserving_op or (domain, op_type) in (
        # *_CLIPPING_OPS,
        # *_PADDING_OPS,
        # *_SELECTOR_OPS,
        ("", "Concat"),
        ("", "Scatter"),
        ("", "ScatterElements"),
        ("", "ScatterND"),
    )


def _is_htp_interpolation_op(op_type: str, domain: str = "") -> bool:
    """
    Returns True if op_type can be considered an interpolation op in HTP.
    Although these operators aren't strictly data movement ops,
    HTP reuses the same quantization encoding for both input and output of
    the interpolation ops
    """
    # TODO: Absorb this function into redesigned config file
    return (domain, op_type) in (
        ("", "Resize"),
        ("", "Upsample"),
        ("qti_aisw", "CropAndResize"),
    )


def _is_metadata_op(op_type: str, domain: str = "") -> bool:
    return (domain, op_type) in (
        ("", "Shape"),
        ("", "Size"),
    )


def _parse(markdown: str, reference_opset_version: int = 24) -> dict[str, list[str]]:
    """
    Parse ONNX->QNN inverse mapping table generated based on official QAIRT documentation
    See https://docs.qualcomm.com/nav/home/SupportedOps.html?product=924033590759186372

    Args:
        markdown: A markdown table mapping ONNX operators to QNN IR operators.
        reference_opset_version: Reference ONNX opset version in official QAIRT documentation

    Returns:
        A dictionary mapping ONNX operator names to a list of corresponding QNN IR operator names.
    """
    onnx_to_qnn_ir = {}
    rows = markdown.strip().split("\n")[2:]  # Skip the header and separator lines

    not_found = []

    for row in rows:
        _, onnx_op, qnn_ir_op, *_ = (entry.strip() for entry in row.split("|"))

        if onnx_op not in _all_op_schemas:
            not_found.append(onnx_op)
            continue

        onnx_to_qnn_ir.setdefault(onnx_op, []).append(qnn_ir_op)

    if not_found and onnx.defs.onnx_opset_version() >= reference_opset_version:
        # Internal error; This should never happen unless for a bug
        raise AssertionError(
            f"Found non-existent operator(s) in the internal mapping table: {not_found}."
        )

    return onnx_to_qnn_ir


_onnx_to_qnn_ir: dict[str, list[str]] = _parse(
    """
| ONNX Operator        | QNN IR Operation         |
|----------------------|--------------------------|
| Abs                  | ElementWiseAbs           |
| Add                  | ElementWiseAdd           |
| And                  | ElementWiseAnd           |
| ArgMax               | Argmax                   |
| ArgMin               | Argmin                   |
| Asin                 | ElementWiseAsin          |
| Atan                 | ElementWiseAtan          |
| AveragePool          | PoolAvg2d                |
| AveragePool          | PoolAvg3d                |
| BatchNormalization   | Batchnorm                |
| Cast                 | Cast                     |
| Ceil                 | ElementWiseCeil          |
| Clip                 | ReluMinMax               |
| Col2Im               | Col2Im                   |
| Concat               | Concat                   |
| ConstantOfShape      | ConstantOfShape          |
| Conv                 | Conv2d                   |
| Conv                 | Conv3d                   |
| Conv                 | DepthWiseConv2d          |
| ConvTranspose        | TransposeConv2d          |
| ConvTranspose        | TransposeConv3d          |
| Cos                  | ElementWiseCos           |
| CumSum               | CumulativeSum            |
| DepthToSpace         | DepthToSpace             |
| DequantizeLinear     | Dequantize               |
| Div                  | ElementWiseDivide        |
| Elu                  | Elu                      |
| Equal                | ElementWiseEqual         |
| Exp                  | ElementWiseExp           |
| Flatten              | Reshape                  |
| Floor                | ElementWiseFloor         |
| Gather               | Gather                   |
| GatherElements       | GatherElements           |
| GatherND             | GatherNd                 |
| Gelu                 | Gelu                     |
| Gemm                 | FullyConnected           |
| GlobalAveragePool    | PoolAvg2d                |
| GlobalAveragePool    | PoolAvg3d                |
| GlobalMaxPool        | PoolMax2d                |
| GlobalMaxPool        | PoolMax3d                |
| Greater              | ElementWiseGreater       |
| GreaterOrEqual       | ElementWiseGreaterEqual  |
| GridSample           | GridSample               |
| GroupNormalization   | GroupNorm                |
| GRU                  | Gru                      |
| HardSwish            | HardSwish                |
| InstanceNormalization| InstanceNorm             |
| IsInf                | IsInf                    |
| IsNaN                | ElementWiseNotEqual      |
| IsNaN                | IsNan                    |
| LayerNormalization   | LayerNorm                |
| LeakyRelu            | Prelu                    |
| Less                 | ElementWiseLess          |
| LessOrEqual          | ElementWiseLessEqual     |
| Log                  | ElementWiseLog           |
| LogSoftmax           | LogSoftmax               |
| LpNormalization      | L2Norm                   |
| LpPool               | L2Pool2d                 |
| LRN                  | Lrn                      |
| LSTM                 | Lstm                     |
| MatMul               | MatMul                   |
| MatMul               | FullyConnected           |
| Max                  | ElementWiseMaximum       |
| MaxPool              | PoolMax2d                |
| MaxPool              | PoolMax3d                |
| MaxRoiPool           | RoiPooling               |
| Min                  | ElementWiseMinimum       |
| Mod                  | ElementWiseFmod          |
| Mod                  | ElementWiseMod           |
| Mul                  | ElementWiseMultiply      |
| Neg                  | ElementWiseNeg           |
| NonMaxSuppression    | NonMaxSuppression        |
| NonZero              | NonZero                  |
| Not                  | ElementWiseNot           |
| OneHot               | OneHot                   |
| Or                   | ElementWiseOr            |
| Pad                  | Pad                      |
| Pow                  | ElementWisePower         |
| PRelu                | Prelu                    |
| QLinearConv          | Conv2d                   |
| QLinearConv          | Conv3d                   |
| QLinearConv          | DepthWiseConv2d          |
| QLinearMatMul        | MatMul                   |
| QuantizeLinear       | Quantize                 |
| RandomUniformLike    | RandomUniformLike        |
| Reciprocal           | ElementWiseDivide        |
| ReduceMax            | ReduceMax                |
| ReduceMean           | ReduceMean               |
| ReduceMin            | ReduceMin                |
| ReduceProd           | ReduceProd               |
| ReduceSum            | ReduceSum                |
| ReduceSumSquare      | ReduceSumSquare          |
| Relu                 | Relu                     |
| Reshape              | Reshape                  |
| Resize               | Resize                   |
| RMSNormalization     | RmsNorm                  |
| RoiAlign             | RoiAlign                 |
| RotaryEmbedding      | RotaryEmbedding          |
| Round                | ElementWiseRound         |
| Scatter              | ScatterElements          |
| ScatterElements      | ScatterElements          |
| ScatterND            | ScatterNd                |
| Shape                | Shape                    |
| Sigmoid              | Sigmoid                  |
| Sign                 | ElementWiseSign          |
| Sin                  | ElementWiseSin           |
| Slice                | StridedSlice             |
| Softmax              | Softmax                  |
| Softplus             | ElementWiseSoftplus      |
| SpaceToDepth         | SpaceToDepth             |
| Split                | Split                    |
| Sqrt                 | ElementWiseSquareRoot    |
| Squeeze              | Reshape                  |
| STFT                 | Stft                     |
| Sub                  | ElementWiseSubtract      |
| Sum                  | ElementWiseAdd           |
| Tanh                 | Tanh                     |
| Tile                 | Tile                     |
| TopK                 | TopK                     |
| Transpose            | Transpose                |
| Unsqueeze            | Reshape                  |
| Where                | ElementWiseSelect        |
| Xor                  | ElementWiseXor           |
"""
)

del _parse


def _convert_version_with_external_weights(model, target_opset_version):
    """
    Upgrade opset version with weights flushed to disk temporarily
    """
    regular_tensors = {
        tensor.name
        for tensor in _get_all_tensors(model)
        if not uses_external_data(tensor)
    }

    with tempfile.TemporaryDirectory() as tmp_dir:
        onnx_file = os.path.join(tmp_dir, "model.onnx")

        # Temporarily switch regular (internal) tensors to external
        onnx.save_model(
            model,
            onnx_file,
            save_as_external_data=True,
            location="model.data",
        )
        external_tensors = {
            tensor.name: tensor.external_data[:]
            for tensor in _get_all_tensors(model)
            if uses_external_data(tensor)
        }

        model = onnx.version_converter.convert_version(model, target_opset_version)

        # Restore original state of the model
        for tensor in _get_all_tensors(model):
            if tensor.name in external_tensors:
                # Step 1. Restore external_data of all tensors
                # NOTE: This step is only necessary in onnx < 1.19,
                # where version converter strips away external_data information
                external_data = external_tensors[tensor.name]
                tensor.data_location = TensorProto.EXTERNAL
                del tensor.external_data[:]
                tensor.external_data.extend(external_data)

                # Step 2. Load raw_data of tensors that were original non-external
                if tensor.name in regular_tensors:
                    load_external_data_for_tensor(tensor, tmp_dir)
                    tensor.data_location = TensorProto.DEFAULT
                    del tensor.external_data[:]

    return model


def _convert_version(
    model: onnx.ModelProto, target_opset_version: int
) -> onnx.ModelProto:
    if any(uses_external_data(tensor) for tensor in _get_all_tensors(model)):
        model = _convert_version_with_external_weights(model, target_opset_version)
    else:
        try:
            model = onnx.version_converter.convert_version(model, target_opset_version)
        except Exception as e:  # pylint: disable=broad-exception-caught
            # convert_version throws an exception on model > 2GB the observed exception was a
            # RuntimeError exception about ir_version, but possible other exceptions could be
            # triggered. leaving this very generic for now.
            logger.warning(
                "onnx.version_converter.convert_version failed with exception: %s. Retrying with external data",
                str(e),
            )
            model = _convert_version_with_external_weights(model, target_opset_version)

    logger.info("The opset of the onnx model is updated to %s.", target_opset_version)
    return model


def _convert_version_ir(model: onnx_ir.Model, target_opset_version: int) -> None:
    version_converter.convert_version(
        model, target_version=target_opset_version, fallback=True
    )


def _remove_onnx_qdq_nodes(
    model: onnx.ModelProto,
    base_dir: str = "",
    include_if: bool = True,
) -> List[Dict[str, Union[str, int, np.ndarray]]]:
    graphs = list(_iterate_graphs_recursive(model.graph, include_if=include_if))
    initializers: Dict[str, TensorProto] = {
        init.name: init for graph in graphs for init in graph.initializer
    }
    new_initializers: Dict[int, List[TensorProto]] = defaultdict(list)
    constants: Dict[str, TensorProto] = _get_all_constants(model)
    q_nodes: Dict[str, NodeProto] = {}
    dq_nodes: Dict[str, NodeProto] = {}
    producers: Dict[str, NodeProto] = {}
    consumers: Dict[str, Dict[str, NodeProto]] = defaultdict(dict)
    graph_outputs = set(output.name for graph in graphs for output in graph.output)

    _validate_model(model, constants, consumers, producers, include_if=include_if)

    to_encoding = functools.partial(
        _to_encoding,
        graph_outputs=graph_outputs,
        constants=constants,
        consumers=consumers,
        producers=producers,
    )
    get_lpbq_nodes = functools.partial(
        _get_lpbq_nodes, producers=producers, consumers=consumers, constants=constants
    )
    get_qdq_nodes = functools.partial(
        _get_qdq_nodes, producers=producers, consumers=consumers, constants=constants
    )

    for node in (node for graph in graphs for node in graph.node):
        if node.op_type == "QuantizeLinear":
            q_nodes[node.name] = node
        elif node.op_type == "DequantizeLinear":
            dq_nodes[node.name] = node

        for inp in node.input:
            consumers[inp].update({node.name: node})
        for out in node.output:
            producers[out] = node

    to_be_removed = {}
    for dq in dq_nodes.values():
        lpbq_nodes = get_lpbq_nodes(dq)
        if lpbq_nodes:
            to_be_removed.update({node.name: node for node in lpbq_nodes})
            continue

        qdq_nodes = get_qdq_nodes(dq)
        if qdq_nodes:
            to_be_removed.update({node.name: node for node in qdq_nodes})

    encodings = {
        dq.name: to_encoding(dq)
        for dq in to_be_removed.values()
        if dq.op_type == "DequantizeLinear"
    }
    encodings = {
        node_name: encoding
        for node_name, encoding in encodings.items()
        if encoding is not None
    }

    # Reconnect nodes
    for graph_idx, dq in (
        (i, node) for i, graph in enumerate(graphs) for node in graph.node
    ):
        if dq.op_type != "DequantizeLinear":
            continue

        producer = producers.get(dq.input[0])
        if producer and producer.op_type == "QuantizeLinear":
            q = producer
            producer = producers.get(q.input[0])
        else:
            q = None

        if dq.output[0] in graph_outputs and not producer:
            # Edge case: This means the model was in form of:
            #   (model_input) --> Q -> DQ -> (model_output)
            # or:
            #   (constant) -----> Q -> DQ -> (model_output)
            #
            # We can't preserve the I/O names in this case
            raise RuntimeError(
                f"Node {q.name} (op_type: {q.op_type}) can't be removed because "
                "it's the only connection between the model's input and output."
            )

        if not q:
            # Standalone DQs can be removed if it only takes static inputs.
            #
            # Before:
            #   (constant) -----> Q -> DQ ----> (consumers or model_output)
            #                               ↑
            #                           dq.output[0]
            #                           (=new_name)
            # After:
            #   (constant) -------------------> (consumers or model_output)
            #                               ↑
            #                           dq.output[0]
            #                           (=new_name)
            const = constants.get(dq.input[0])

            if const and const.name not in initializers:
                const_node = producers[const.name]
                to_be_removed[const_node.name] = const_node

            if const and dq.name in encodings:
                new_name = dq.output[0]
                e = encodings[dq.name]
                init = initializers[dq.output[0]] = _dequantize_const(
                    const,
                    name=new_name,
                    y_scale=e.get("y_scale", e.get("per_channel_float_scale")),
                    y_zero_point=e.get("y_zero_point"),
                    axis=e.get("axis"),
                    block_size=e.get("block_size"),
                    output_dtype="float32",
                    per_block_int_scale=e.get("per_block_int_scale"),
                    base_dir=base_dir,
                )
                new_initializers[graph_idx].append(init)

            continue

        if dq.output[0] in graph_outputs:
            # DQ output is part of graph outputs.
            # We should preserve DQ's output name to preserve the graph output name
            #
            # Before:
            #                             +--> consumers
            #   producer -----> Q -> DQ --+--> (model_output)
            #                             ↑
            #                         dq.output[0]
            #                         (=new_name)
            # After:
            #                             +--> consumers
            #   producer -----------------+--> (model_output)
            #                             ↑
            #                         dq.output[0]
            #                         (=new_name)
            new_name = dq.output[0]
        else:
            # Before:
            #   producer -----> Q -> DQ -----> consumers
            #              ↑
            #           q.input[0]
            #          (=new_name)
            # After:
            #   producer --------------------> consumers
            #              ↑
            #           q.input[0]
            #          (=new_name)
            new_name = q.input[0]

        for consumer in consumers[dq.output[0]].values():
            for i, inp in enumerate(consumer.input):
                if inp == dq.output[0]:
                    consumer.input[i] = new_name
        if producer:
            for i, out in enumerate(producer.output):
                if out == q.input[0]:
                    producer.output[i] = new_name

    # NOTE: Each graph is rebuilt before its nodes are walked for nested bodies, since
    # rebuilding graph.node copies the bodies they hold.
    for i, graph in enumerate(
        _iterate_graphs_recursive(model.graph, include_if=include_if)
    ):
        included_nodes = set()
        node = []
        # Same nodes as rebuilding from producers.values(): skip nodes without outputs,
        # and keep only the first node of each name.
        for n in graph.node:
            if (
                n.output
                and n.name not in to_be_removed
                and n.name not in included_nodes
            ):
                included_nodes.add(n.name)
                node.append(n)

        graph.ClearField("node")
        graph.node.extend(node)

        # Existing initializers are left in place and only the new ones are appended.
        # Re-serializing the whole set via ClearField + extend would needlessly re-encode
        # large tensors (e.g. a ~2 GiB tied lm_head weight) and overflow protobuf's 2 GiB
        # message ceiling.
        graph.initializer.extend(new_initializers.get(i, []))

    # Remove unused constants (scale/zero_point). Unlike onnxruntime's ONNXModel.remove_unused_constant, this
    # keeps top-level constants read only by a body.
    used = graph_outputs | {
        name
        for node in _iterate_graph_nodes_recursive(model.graph)
        for name in node.input
    }
    for graph in _iterate_graphs_recursive(model.graph, include_if=include_if):
        unused_nodes = [
            node
            for node in graph.node
            if node.op_type == "Constant" and node.output[0] not in used
        ]
        for node in unused_nodes:
            graph.node.remove(node)

        unused_inits = [init for init in graph.initializer if init.name not in used]
        for init in unused_inits:
            graph.initializer.remove(init)
            for graph_input in graph.input:
                if graph_input.name == init.name:
                    graph.input.remove(graph_input)

    # Convert removed Q/DQ nodes to encoding
    return list(encodings.values())


def _validate_model(
    model: ModelProto,
    constants: Dict[str, TensorProto],
    consumers: Dict[str, Dict[str, NodeProto]],
    producers: Dict[str, NodeProto],
    include_if: bool = True,
) -> None:
    invalid_nodes = []

    for node in (
        n
        for graph in _iterate_graphs_recursive(model.graph, include_if=include_if)
        for n in graph.node
    ):
        if node.op_type == "QuantizeLinear":
            is_qdq = _is_q_dq_sequence(node, consumers)
        elif node.op_type == "DequantizeLinear":
            is_qdq = _get_qdq_nodes(
                node, producers, consumers, constants
            ) or _is_lpbq_subgraph(node, producers, consumers, constants)
        else:
            continue

        if not is_qdq:
            invalid_nodes.append(node)

    if not invalid_nodes:
        return

    invalid_node_names = ", ".join([node.name for node in invalid_nodes])
    raise RuntimeError(
        f"Invalid QuantizeLinear/DequantizeLinear detected: {invalid_node_names}.\n\n"
        "To import onnx QDQ model, please ensure the following requirements:"
        "  - All QuantizeLinear (if any) must be followed by DequantizeLinear.\n"
        "  - All DequantizeLinaer must be 1) preceded by QuantizeLinear or 2) take static constant as input"
    )


def _to_encoding(
    dq: NodeProto,
    graph_outputs: Set[str],
    constants: Dict[str, TensorProto],
    consumers: Dict[str, Dict[str, NodeProto]],
    producers: Dict[str, NodeProto],
) -> Optional[Dict[str, Union[str, int, np.ndarray]]]:
    q = producers.get(dq.input[0])

    if q and q.op_type != "QuantizeLinear":
        raise RuntimeError(
            f"DequantizeLinear can be only preceded by QuantizeLinear. "
            f"Got {q.op_type} (name: {q.name})"
        )

    for consumer in consumers[dq.output[0]].values():
        if consumer.op_type == "DequantizeLinear":
            lpbq = _get_lpbq_nodes(consumer, producers, consumers, constants)
            if not lpbq:
                raise RuntimeError(
                    f"Back-to-back DequantizeLinear detected at {dq.name}. "
                    "Back-to-back DequantizeLinear is only supported in LPBQ"
                )
            return None

    if dq.output[0] in graph_outputs:
        input_name = dq.output[0]
    else:
        input_name = q.input[0] if q else dq.output[0]

    lpbq = _get_lpbq_nodes(dq, producers, consumers, constants)
    if lpbq:
        *_, scale_dq = lpbq
        scale = {
            "per_block_int_scale": to_array(constants[scale_dq.input[0]]),
            "per_channel_float_scale": to_array(constants[scale_dq.input[1]]),
        }
        per_tensor = False
    else:
        scale_arr = to_array(constants[dq.input[1]])
        per_tensor = scale_arr.ndim == 0
        scale = {"y_scale": scale_arr}

    if len(dq.input) > 2:
        zp_name = dq.input[2]
        zp_tensor_proto = constants[zp_name]

        if zp_tensor_proto.data_type not in (
            TensorProto.INT4,
            TensorProto.INT8,
            TensorProto.INT16,
            TensorProto.INT32,
            TensorProto.UINT4,
            TensorProto.UINT8,
            TensorProto.UINT16,
        ):
            raise RuntimeError(
                f'Found zero_point "{zp_name}" with unsupported dtype '
                f"{onnx.helper.tensor_dtype_to_string(zp_tensor_proto.data_type)}. "
                "Only [u]int4, [u]int8, [u]int16, and int32 are supported."
            )

        zp = to_array(zp_tensor_proto)
        output_dtype = zp_tensor_proto.data_type
    else:
        zp = None
        try:
            output_dtype = (
                next(attr.i for attr in q.attribute if attr.name == "output_dtype")
                if q
                else TensorProto.UINT8
            )
        except StopIteration:
            # ONNX assumes uint8 if neither zero_point nor output_dtype is specified
            output_dtype = TensorProto.UINT8

    *_, output_dtype = (
        onnx.helper.tensor_dtype_to_string(output_dtype).lower().split(".")
    )

    encoding = {
        "name": input_name,
        "output_dtype": output_dtype,
        **scale,
    }

    if zp is not None:
        encoding["y_zero_point"] = zp

    for attr in dq.attribute:
        if attr.name == "axis":
            encoding["axis"] = attr.i
        elif attr.name == "block_size":
            encoding["block_size"] = attr.i
        elif attr.name == "output_dtype":
            output_dtype = onnx.helper.tensor_dtype_to_np_dtype(attr.i)
            if output_dtype != encoding["output_dtype"]:
                raise RuntimeError(
                    f"Attribute output_dtype={output_dtype} of node {dq.name} "
                    "is inconsistent with "
                    f"the dtype of zero_point {encoding['output_dtype']} "
                )

    # ONNX QuantizeLinear's axis and block_size attributes are set to 1 and 0
    # respectively, sometimes even for per-tensor QDQ. Pop them to avoid confusion.
    if per_tensor:
        encoding.pop("axis", None)
        encoding.pop("block_size", None)

    return encoding


def _iterate_graph_nodes_recursive(graph: onnx.GraphProto) -> Iterable[onnx.NodeProto]:
    for node in graph.node:
        yield node

        if node.op_type == "If":
            for attr in node.attribute:
                # then/else branch subgraphs
                yield from _iterate_graph_nodes_recursive(attr.g)

        elif node.op_type in ("Loop", "Scan"):
            body = next(attr for attr in node.attribute if attr.name == "body")
            yield from _iterate_graph_nodes_recursive(body.g)


def _iterate_graphs_recursive(
    graph: onnx.GraphProto, include_if: bool = True
) -> Iterable[onnx.GraphProto]:
    """
    Yield ``graph`` followed by every Control-flow body nested inside it, depth first.

    Control-flow ops carry their bodies as graph-valued attributes rather than as nodes, so a
    plain walk over ``graph.node`` never sees them.

    NOTE: ``Loop`` bodies are deliberately not yielded, nor are ``If`` branches if
    ``include_if`` is unset:

        main: Relu -> Scan -> If
                      body: Add
                            If: then_branch, else_branch

        include_if=False: main, body
        include_if=True:  main, body, body/If then_branch, body/If else_branch,
                          If then_branch, If else_branch

    :param graph: Graph to walk
    :param include_if: Whether to also yield the then/else branches of ``If`` nodes
    :return: Iterator over ``graph`` and the bodies within it
    """
    yield graph
    for node in graph.node:
        if node.op_type == "Scan":
            for attr in node.attribute:
                if attr.name == "body":
                    yield from _iterate_graphs_recursive(attr.g, include_if=include_if)
        elif include_if and node.op_type == "If":
            for attr in node.attribute:
                if attr.type == onnx.AttributeProto.GRAPH:
                    yield from _iterate_graphs_recursive(attr.g, include_if=include_if)


def _iterate_graphs_recursive_ir(
    graph: onnx_ir.Graph,
    include_loop: bool = False,
    include_if: bool = True,
) -> Iterable[onnx_ir.Graph]:
    """
    Yield ``graph`` followed by every Control-flow body nested inside it, depth first.

    Control-flow ops carry their bodies as graph-valued attributes rather than as nodes, so a
    plain walk over ``graph.node`` never sees them.

    NOTE: ``Loop`` bodies are deliberately not yielded unless ``include_loop`` is set, nor are
    ``If`` branches if ``include_if`` is unset.
    """
    yield graph

    for node in graph:
        if node.op_type == "Scan" or (include_loop and node.op_type == "Loop"):
            yield from _iterate_graphs_recursive_ir(
                node.attributes["body"].as_graph(),
                include_loop=include_loop,
                include_if=include_if,
            )

        elif include_if and node.op_type == "If":
            for attr in node.attributes.values():
                if attr.type == onnx_ir.AttributeType.GRAPH:
                    yield from _iterate_graphs_recursive_ir(
                        attr.as_graph(),
                        include_loop=include_loop,
                        include_if=include_if,
                    )


def _get_all_constants(
    model: onnx.ModelProto, consumers: dict[str, list[onnx.NodeProto]] | None = None
) -> dict[str, onnx.TensorProto]:
    """
    Get all constants in the ONNX model, including
      * Initializers
      * Output of Constant nodes.
      * Output of Identity nodes that takes initializers or Constant nodes as input (recursively).
    """
    if consumers is None:
        consumers = {}
        for node in _iterate_graph_nodes_recursive(model.graph):
            for input_name in node.input:
                consumers.setdefault(input_name, []).append(node)

    constants: dict[str, onnx.TensorProto] = {
        const.name: const for const in _get_all_tensors(model)
    }

    constants |= {
        const_node.output[0]: attr.t
        for const_node in _iterate_graph_nodes_recursive(model.graph)
        if const_node.op_type == "Constant"
        for attr in const_node.attribute
        if attr.HasField("t")
    }

    for const in constants.copy().values():
        queue = consumers.get(const.name, []).copy()
        while queue:
            consumer = queue.pop()
            if consumer.op_type == "Identity":
                constants[consumer.output[0]] = const
                queue += consumers.get(consumer.output[0], [])

    return constants


def _get_all_constants_ir(
    graph: onnx_ir.Graph,
) -> Dict[str, onnx_ir.Value]:
    """
    IR-native counterpart of :func:`_get_all_constants`. Get all constants in ``graph``,
    including:
      * Initializers
      * Output of Constant nodes.
      * Output of Identity nodes that takes initializers or Constant nodes as input (recursively).

    Returns ``Value`` handles rather than eagerly materialized numpy arrays.
    """
    constants: Dict[str, onnx_ir.Value] = {}
    for subgraph in _iterate_graphs_recursive_ir(graph, include_loop=True):
        constants.update(subgraph.initializers)

        for node in subgraph:
            if node.op_type == "Constant":
                value_attr = node.attributes.get("value")
                if (
                    value_attr is not None
                    and value_attr.type == onnx_ir.AttributeType.TENSOR
                ):
                    out = node.outputs[0]
                    out.const_value = value_attr.as_tensor()
                    constants[out.name] = out

    for const in list(constants.values()):
        queue = list(const.consumers())
        while queue:
            consumer = queue.pop()
            if consumer.op_type == "Identity":
                out = consumer.outputs[0]
                constants[out.name] = const
                queue.extend(out.consumers())

    return constants


def to_array_ir(value: onnx_ir.Value) -> np.ndarray:
    """IR-native counterpart of :func:`to_array`."""
    return value.const_value.numpy()


def _get_qdq_nodes(
    dq: NodeProto,
    producers: Dict[str, NodeProto],
    consumers: Dict[str, Dict[str, NodeProto]],
    constants: Dict[str, TensorProto],
) -> List[NodeProto]:
    if dq.op_type != "DequantizeLinear":
        raise ValueError(
            f"_get_qdq_nodes can only take DequantizeLinear node as input; got {dq.op_type}"
        )

    qdq_nodes = []
    q = producers.get(dq.input[0])

    if not q:
        if set(dq.input) <= constants.keys():
            # Standalone DQ with static inputs
            qdq_nodes.append(dq)
    elif (
        _is_q_dq_sequence(q, consumers)
        # Scale and zp must be constants.
        and set(q.input[1:]) <= constants.keys()
    ):
        qdq_nodes.extend([q, *consumers[q.output[0]].values()])

    return qdq_nodes


def _get_lpbq_nodes(
    dq: NodeProto,
    producers: Dict[str, NodeProto],
    consumers: Dict[str, Dict[str, NodeProto]],
    constants: Dict[str, TensorProto],
) -> List[NodeProto]:
    if dq.op_type != "DequantizeLinear":
        raise ValueError(
            f"_get_lpbq_nodes can only take DequantizeLinear node as input; got {dq.op_type}"
        )

    scale_dq = producers.get(dq.input[1])

    if not scale_dq:
        return []

    is_lpbq = (
        set(scale_dq.input) <= constants.keys()
        and set(dq.input[2:]) <= constants.keys()
    )

    q = producers.get(dq.input[0])
    if q:
        is_lpbq &= (
            _is_q_dq_sequence(q, consumers)
            # Input of Q must be constant
            and q.input[0] in constants
        )

    if is_lpbq:
        return [q, dq, scale_dq] if q else [dq, scale_dq]

    return []


def _is_q_dq_sequence(q: NodeProto, consumers: Dict[str, Dict[str, NodeProto]]):
    return (
        q.op_type == "QuantizeLinear"
        and all(
            # All Q must be followed by DQ
            consumer.op_type == "DequantizeLinear"
            # Q-DQ must share same scale and zp
            and consumer.input[1:] == q.input[1:]
            # This rules out LPBQ which takes runtime-computed scale as input
            for consumer in consumers[q.output[0]].values()
        )
    )


def _is_lpbq_subgraph(
    dq: NodeProto,
    producers: Dict[str, NodeProto],
    consumers: Dict[str, Dict[str, NodeProto]],
    constants: Dict[str, TensorProto],
) -> bool:
    """
    per_channel_float_scale -----+
                                 +--> DequantizeLinear -----+ (blockwise scale)
       per_block_uint_scale -----+        (1st DQ)          |
                                                    +-------+---------+
                                                    V                 V
                                 weight ---> QuantizeLinear -> DequantizeLinear -> ...
                                                                   (2nd DQ)
    """
    if dq.op_type != "DequantizeLinear":
        raise ValueError(
            f"_is_lpbq_subgraph can only take DequantizeLinear node as input; got {dq.op_type}"
        )

    is_2nd_dq = bool(_get_lpbq_nodes(dq, producers, consumers, constants))
    is_1st_dq = all(
        consumer.op_type == "DequantizeLinear"
        and _get_lpbq_nodes(consumer, producers, consumers, constants)
        for consumer in consumers[dq.output[0]].values()
    )
    return is_1st_dq or is_2nd_dq


def _get_node_attribute(node: NodeProto, name: str):
    """
    Return the value of a node's attribute specified by its name

    :param node: NodeProto object to retrieve the attribute from
    :param name: string containing the name of the attribute to retrieve
    :return: value of the attribute
    """
    for item in node.attribute:
        if item.name == name:
            return onnx.helper.get_attribute_value(item)
    return None


def contains_tensor_type(
    model: ModelProto | onnx_ir.Model,
    tensor_type: int | List[int],
    include_if: bool = True,
) -> bool:
    """
    Returns True if the model contains the specified tensor type(s).

    A ``ModelProto`` is read through a no-copy ``onnx_ir`` view. An ``onnx_ir.Model`` is read as-is.
    """
    if isinstance(model, ModelProto):
        model = onnx_ir.from_proto(model)
    if isinstance(tensor_type, int):
        tensor_type = [tensor_type]
    tensor_type = {onnx_ir.DataType(t) for t in tensor_type}
    # Control-flow bodies can compute in a different type than the top-level graph
    graphs = list(_iterate_graphs_recursive_ir(model.graph, include_if=include_if))
    if any(
        value.dtype in tensor_type
        for graph in graphs
        for value in itertools.chain(
            graph.inputs, graph.outputs, graph.initializers.values()
        )
    ):
        return True

    for node in (node for graph in graphs for node in graph):
        if node.op_type == "Cast":
            cast_type = node.attributes.get("to")
            if cast_type is not None and cast_type.as_int() in tensor_type:
                return True

        if node.op_type in ("Constant", "ConstantOfShape"):
            value = node.attributes.get("value")
            if value is not None and value.as_tensor().dtype in tensor_type:
                return True

    return False


def _encoding_equal(enc1: Mapping | None, enc2: Mapping | None) -> bool:
    return bool(
        enc1 is not None
        and enc2 is not None
        and enc1["output_dtype"] == enc2["output_dtype"]
        and np.array_equal(enc1["y_scale"], enc2["y_scale"])
        and np.array_equal(enc1.get("y_zero_point", 0), enc2.get("y_zero_point", 0))
        and np.array_equal(enc1.get("axis"), enc2.get("axis"))
        and np.array_equal(enc1.get("block_size"), enc2.get("block_size"))
        and np.array_equal(
            enc1.get("per_channel_float_scale"), enc2.get("per_channel_float_scale")
        )
        and np.array_equal(
            enc1.get("per_block_int_scale"), enc2.get("per_block_int_scale")
        )
    )


def _get_reduce_axes(
    node: onnx.NodeProto, constants: Mapping[str, onnx.TensorProto]
) -> Optional[np.ndarray]:
    """Return the static ``axes`` of a Reduce* node, or None if they aren't static.

    ``axes`` is the optional second input since opset 18 and an attribute before that.
    """
    if len(node.input) > 1 and node.input[1]:
        if node.input[1] not in constants:
            return None
        return to_array(constants[node.input[1]])
    attr = next((attr for attr in node.attribute if attr.name == "axes"), None)
    return np.array(attr.ints) if attr is not None else None


def _get_reduce_axes_ir(
    node: onnx_ir.Node,
    constants: Mapping[str, onnx_ir.Value],
) -> Optional[np.ndarray]:
    """IR-native counterpart of :func:`_get_reduce_axes`."""
    axes_value = node.inputs[1] if len(node.inputs) > 1 else None
    if axes_value is not None:
        if axes_value.name not in constants:
            return None
        return to_array_ir(constants[axes_value.name])
    axes_attr = node.attributes.get("axes")
    return np.array(axes_attr.as_ints()) if axes_attr is not None else None


def _is_htp_masked_softmax_reducemin(
    node: onnx.NodeProto,
    consumers: Mapping[str, List[onnx.NodeProto]],
    constants: Mapping[str, onnx.TensorProto],
) -> bool:
    """
    Returns True if node is a ReduceMin node within HTP MaskedSoftmax.

    HTP MaskedSoftmax is represented in onnx as

    Softmax(
        Where(mask, x, ReduceMin(x, axis=-1) + B),
        axis=-1,
    )

    where
      - x: 4D
      - B: scalar constant <=-20
    """
    if node.op_type != "ReduceMin":
        return False

    reducemin_axes = _get_reduce_axes(node, constants)
    if reducemin_axes is None or not (
        reducemin_axes.size == 1 and reducemin_axes.item() in (-1, 3)
    ):
        return False

    if node.output[0] not in consumers or len(consumers[node.output[0]]) != 1:
        return False

    (add,) = consumers[node.output[0]]

    if add.op_type != "Add":
        return False

    if add.output[0] not in consumers or len(consumers[add.output[0]]) != 1:
        return False

    B = next(inp for inp in add.input if inp != node.output[0])

    if B not in constants:
        return False

    B = to_array(constants[B])

    if B.size != 1 or B > -20:
        return False

    (where,) = consumers[add.output[0]]

    if where.op_type != "Where":
        return False

    if where.output[0] not in consumers or len(consumers[where.output[0]]) != 1:
        return False

    (softmax,) = consumers[where.output[0]]

    if softmax.op_type != "Softmax":
        return False

    softmax_axis = next(
        (attr.i for attr in softmax.attribute if attr.name == "axis"),
        None,
    )

    if softmax_axis not in (-1, 3):
        return False

    return True


def _is_htp_masked_softmax_reducemin_ir(
    node: onnx_ir.Node,
    constants: Mapping[str, onnx_ir.Value],
) -> bool:
    """IR-native counterpart of :func:`_is_htp_masked_softmax_reducemin`."""
    if node.op_type != "ReduceMin":
        return False

    axes = _get_reduce_axes_ir(node, constants)
    if axes is None or not (axes.size == 1 and axes.item() in (-1, 3)):
        return False

    reduce_output = node.outputs[0]
    reduce_consumers = reduce_output.consumers()
    if len(reduce_consumers) != 1:
        return False
    (add,) = reduce_consumers
    if add.op_type != "Add":
        return False

    add_consumers = add.outputs[0].consumers()
    if len(add_consumers) != 1:
        return False

    # Look the bias up in `constants` rather than reading const_value directly, so a
    # constant routed through Identity nodes is still recognized.
    bias_value = next(
        (value for value in add.inputs if value is not reduce_output), None
    )
    if bias_value is None or bias_value.name not in constants:
        return False
    bias = to_array_ir(constants[bias_value.name])
    if bias.size != 1 or bias.item() > -20:
        return False

    (where,) = add_consumers
    if where.op_type != "Where":
        return False

    where_consumers = where.outputs[0].consumers()
    if len(where_consumers) != 1:
        return False

    (softmax,) = where_consumers
    if softmax.op_type != "Softmax":
        return False

    axis = softmax.attributes.get("axis")
    return (axis.as_int() if axis is not None else None) in (-1, 3)


def _derive_data_movement_op_encodings(
    model: onnx.ModelProto,
    encodings: Mapping[str, Mapping],
    include_if: bool = True,
) -> Dict[str, Dict]:
    data_movement_ops = [
        node
        for graph in _iterate_graphs_recursive(model.graph, include_if=include_if)
        for node in graph.node
        if _is_grid_equivariant_op(node.op_type, domain=node.domain)
        # Export-time encoding propagation is safe
        or (node.domain, node.op_type) in _CLIPPING_OPS
        or (node.domain, node.op_type) in _PADDING_OPS
        or (node.domain, node.op_type) in _SELECTOR_OPS
        # QDQ(Cast(QDQ(x))) == Cast(QDQ(x)) for any float target dtype
        or _is_float_cast(node)
    ]

    new_encodings = {}
    consumers: Mapping[str, List[onnx.NodeProto]] = defaultdict(list)
    constants: Mapping[str, onnx.TensorProto] = _get_all_constants(model)

    for graph in _iterate_graphs_recursive(model.graph, include_if=include_if):
        for node in graph.node:
            for inp in node.input:
                consumers[inp].append(node)

    def derive_encoding(node: onnx.NodeProto):
        derived_encodings = {}

        # Skip deriving encodings if node is a ReduceMin node within HTP MaskedSoftmax
        # subgraph. This is a temporary workaround for GenAI Notebooks relying
        # on aimet-torch which doesn't support MaskedSoftmax as supergroup yet.
        # In aimet-torch, even if the user manually removed all intermediate quantizers
        # within MaskedSoftmax subgraph, ReduceMin's output encoding will be
        # re-populated during export since it is a grid-preserving op. As a result,
        # this intermediate encoding prevents QAIRT Quantizer V2 (IRQV2) from
        # pattern-matching MaskedSoftmax subgraph as supergroup.
        # TODO(#7434): Remove this workaround once aimet-torch supports MaskedSoftmax as supergroup
        if _is_htp_masked_softmax_reducemin(node, consumers, constants):
            return derived_encodings

        input_names = [
            name
            for i, name in enumerate(node.input)
            if _is_float_input(node.op_type, i)
        ]
        output_names = [
            name
            for i, name in enumerate(node.output)
            if _is_float_output(node.op_type, i)
        ]

        if node.op_type == "Pad":
            # Some models containing ``y = Pad(x, -inf)`` rely their accuracy on
            # the fact that y always inherits x's encoding. Although technically
            # this is a bug, we keep this as a temporary workaround for those models.
            # TODO: Remove this once Pad is properly treated as grid-equivariant
            can_propagate_forward = node.input[0] in encodings
        else:
            can_propagate_forward = all(
                _encoding_equal(encodings.get(inp), encodings.get(input_names[0]))
                for inp in input_names[1:]
            )

        can_propagate_backward = all(
            _encoding_equal(encodings.get(out), encodings.get(output_names[0]))
            for out in output_names[1:]
        )

        for input_name, output_name in itertools.product(input_names, output_names):
            inp_encoding = encodings.get(input_name)
            out_encoding = encodings.get(output_name)

            if inp_encoding and out_encoding:
                # Both input and output encoding already exists; skip
                continue

            # Only per-tensor encodings can be safely propagated through data movement ops
            # because some data movement ops such as Reshape and Transpose can't reuse
            # the same channel/block axes across inputs and outputs
            # Cast input may not be float (e.g. int64 -> float), so only propagate forward
            if (
                out_encoding
                and out_encoding.get("axis") is None
                and can_propagate_backward
                and node.op_type != "Cast"
            ):
                if len(consumers[input_name]) > 1:
                    # If input has more than one consumer or if there are more than one output,
                    # it is NOT safe to reuse output encoding for input quantization
                    continue
                else:
                    # Reuse output encoding for input quantization
                    derived_encodings.update({input_name: out_encoding.copy()})
                    continue

        for output_name in output_names:
            # Always propagate first input forward. This only matters for
            # Pad ops due to special handling above. All other ops will have
            # identical encodings for all inputs if `can_propagate_forward`.
            # TODO: Revisit this once Pad is properly treated as grid-equivariant
            inp_encoding = encodings.get(input_names[0])
            # Only per-tensor encodings can be safely propagated through data movement ops
            # because some data movement ops such as Reshape and Transpose can't reuse
            # the same channel/block axes across inputs and outputs
            if (
                inp_encoding
                and inp_encoding.get("axis") is None
                and can_propagate_forward
                and encodings.get(output_name) is None
            ):
                # Reuse input encoding for output quantization
                derived_encodings.update({output_name: inp_encoding.copy()})
                continue

        return derived_encodings

    for node in data_movement_ops:
        enc = derive_encoding(node)
        new_encodings |= enc
        encodings |= enc

    # Repeat in reverse-DFS order
    for node in reversed(data_movement_ops):
        enc = derive_encoding(node)
        new_encodings |= enc
        encodings |= enc

    return {key: enc for key, enc in new_encodings.items()}


def _derive_data_movement_op_encodings_ir(
    model: onnx_ir.Model,
    encodings: Mapping[str, Mapping],
    include_if: bool = True,
) -> dict[str, dict]:
    graphs = list(_iterate_graphs_recursive_ir(model.graph, include_if=include_if))
    data_movement_ops = [
        node
        for graph in graphs
        for node in graph
        if _is_grid_equivariant_op(node.op_type, domain=node.domain)
        or (node.domain, node.op_type) in _CLIPPING_OPS
        or (node.domain, node.op_type) in _PADDING_OPS
        or (node.domain, node.op_type) in _SELECTOR_OPS
        # QDQ(Cast(QDQ(x))) == Cast(QDQ(x)) for any float target dtype
        or _is_float_cast_ir(node)
    ]

    new_encodings = {}
    constants = _get_all_constants_ir(model.graph)

    def derive_encoding(node: onnx_ir.Node):
        derived_encodings = {}

        # Skip deriving encodings if node is a ReduceMin node within HTP MaskedSoftmax
        # subgraph. This is a temporary workaround for GenAI Notebooks relying
        # on aimet-torch which doesn't support MaskedSoftmax as supergroup yet.
        # In aimet-torch, even if the user manually removed all intermediate quantizers
        # within MaskedSoftmax subgraph, ReduceMin's output encoding will be
        # re-populated during export since it is a grid-preserving op. As a result,
        # this intermediate encoding prevents QAIRT Quantizer V2 (IRQV2) from
        # pattern-matching MaskedSoftmax subgraph as supergroup.
        # TODO(#7434): Remove this workaround once aimet-torch supports MaskedSoftmax as supergroup
        if _is_htp_masked_softmax_reducemin_ir(node, constants):
            return derived_encodings

        input_values = [
            value
            for index, value in enumerate(node.inputs)
            if _is_float_input(node.op_type, index)
        ]
        input_names = [
            (value.name if value is not None else "") or "" for value in input_values
        ]
        output_names = [
            output.name or ""
            for index, output in enumerate(node.outputs)
            if _is_float_output(node.op_type, index)
        ]

        if node.op_type == "Pad":
            # Some models containing ``y = Pad(x, -inf)`` rely their accuracy on
            # the fact that y always inherits x's encoding. Although technically
            # this is a bug, we keep this as a temporary workaround for those models.
            # TODO: Remove this once Pad is properly treated as grid-equivariant
            can_propagate_forward = node.inputs[0].name in encodings
        else:
            can_propagate_forward = all(
                _encoding_equal(
                    encodings.get(input_name), encodings.get(input_names[0])
                )
                for input_name in input_names[1:]
            )

        can_propagate_backward = all(
            _encoding_equal(encodings.get(output_name), encodings.get(output_names[0]))
            for output_name in output_names[1:]
        )

        for input_value, output_name in itertools.product(input_values, output_names):
            input_name = (input_value.name if input_value is not None else "") or ""
            input_encoding = encodings.get(input_name)
            output_encoding = encodings.get(output_name)

            if input_encoding and output_encoding:
                # Both input and output encoding already exists; skip
                continue

            # Only per-tensor encodings can be safely propagated through data movement ops
            # because some data movement ops such as Reshape and Transpose can't reuse
            # the same channel/block axes across inputs and outputs
            # Cast input may not be float (e.g. int64 -> float), so only propagate forward
            if (
                output_encoding
                and output_encoding.get("axis") is None
                and can_propagate_backward
                and node.op_type != "Cast"
            ):
                if input_value is None or len(input_value.consumers()) > 1:
                    # If input has more than one consumer or if there are more than one output,
                    # it is NOT safe to reuse output encoding for input quantization
                    continue
                derived_encodings.update({input_name: output_encoding.copy()})
                continue

        for output_name in output_names:
            # Always propagate first input forward. This only matters for
            # Pad ops due to special handling above. All other ops will have
            # identical encodings for all inputs if `can_propagate_forward`.
            # TODO: Revisit this once Pad is properly treated as grid-equivariant
            input_encoding = encodings.get(input_names[0])
            # Only per-tensor encodings can be safely propagated through data movement ops
            # because some data movement ops such as Reshape and Transpose can't reuse
            # the same channel/block axes across inputs and outputs
            if (
                input_encoding
                and input_encoding.get("axis") is None
                and can_propagate_forward
                and encodings.get(output_name) is None
            ):
                derived_encodings.update({output_name: input_encoding.copy()})
                continue

        return derived_encodings

    for node in data_movement_ops:
        derived = derive_encoding(node)
        new_encodings |= derived
        encodings |= derived

    # Repeat in reverse-DFS order
    for node in reversed(data_movement_ops):
        derived = derive_encoding(node)
        new_encodings |= derived
        encodings |= derived

    return {key: encoding for key, encoding in new_encodings.items()}


def _get_effective_encoding(
    tensor: str,
    producers: Mapping[str, onnx.NodeProto],
    encodings: Mapping[str, Mapping],
) -> Optional[Mapping]:
    """
    Returns encoding for tensor, propagating upwards through grid preserving ops if necessary
    """
    if tensor in encodings:
        return encodings[tensor]

    producer = producers.get(tensor)
    if not producer:
        return None

    if (
        _is_grid_preserving_op(producer.op_type, domain=producer.domain)
        and producer.input
    ):
        # Only float outputs inherit the input grid.
        # Integer outputs such as TopK indices don't share the input's grid
        if producer.domain == "" and not _is_float_output(
            producer.op_type, list(producer.output).index(tensor)
        ):
            return None
        return _get_effective_encoding(producer.input[0], producers, encodings)

    return None


_FLOAT_TENSOR_TYPES = (
    TensorProto.FLOAT,
    TensorProto.FLOAT16,
    TensorProto.BFLOAT16,
    TensorProto.DOUBLE,
)


def _is_constant_scalar(
    tensor_name: str,
    constants: Mapping[str, TensorProto],
    base_dir: str = "",
) -> bool:
    tensor = constants.get(tensor_name)
    if tensor is None:
        return False
    array = to_array(tensor, base_dir=base_dir)
    return array.size == 1


def _derive_const_rescale_op_output_encodings(
    model: onnx.ModelProto,
    encodings: Mapping[str, Mapping],
    base_dir: str = "",
) -> Dict[str, Dict]:
    updated_encodings = encodings.copy()
    constants = _get_all_constants(model)
    producers = {output: node for node in model.graph.node for output in node.output}
    for node in model.graph.node:
        if node.op_type not in ("Mul", "Div"):
            continue
        if node.output[0] in updated_encodings:
            continue
        inp_idx, scale_idx = (0, 1)
        if node.op_type == "Mul" and not _is_constant_scalar(
            node.input[1], constants, base_dir
        ):
            inp_idx, scale_idx = scale_idx, inp_idx
        if node.input[scale_idx] in encodings:
            continue  # Skip if rescaling factor is quantized
        if not _is_constant_scalar(node.input[scale_idx], constants, base_dir):
            continue
        if constants[node.input[scale_idx]].data_type not in _FLOAT_TENSOR_TYPES:
            # Mul/Div inputs and outputs share one dtype, so a non-float factor
            # means integer arithmetic (e.g. index computation) that must not be encoded
            continue
        const_factor = to_array(constants[node.input[scale_idx]], base_dir=base_dir)
        if const_factor.item() <= 0:
            continue
        input_encoding = _get_effective_encoding(
            node.input[inp_idx], producers, updated_encodings
        )
        if input_encoding is None:
            continue
        input_scale = input_encoding.get("y_scale")
        if not isinstance(input_scale, float):
            continue

        scale_factor = (
            1 / const_factor.item() if node.op_type == "Div" else const_factor.item()
        )
        if scale_factor == 0 or math.isnan(scale_factor) or math.isinf(scale_factor):
            continue
        output_encoding = input_encoding.copy()
        output_encoding["y_scale"] = input_scale * scale_factor
        updated_encodings[node.output[0]] = output_encoding

        # Insert trivial encoding for constant scale factor
        scale_encoding = input_encoding.copy()
        scale_encoding["y_scale"] = const_factor.item()
        scale_encoding["y_zero_point"] = 0
        updated_encodings[node.input[scale_idx]] = scale_encoding

    new_encodings = {k: v for k, v in updated_encodings.items() if k not in encodings}
    return new_encodings


def to_array(tensor: onnx.TensorProto, base_dir: str = "") -> np.ndarray:
    had_raw_data = tensor.HasField("raw_data")
    try:
        array = onnx.numpy_helper.to_array(tensor, base_dir=base_dir)
        if (
            tensor.data_type == onnx.TensorProto.BFLOAT16
            and array.dtype != ml_dtypes.bfloat16
        ):
            # onnx < 1.19 returns the raw bfloat16 bits as a uint16 array rather than
            # bfloat16 values, so arithmetic on it is silently wrong. Reinterpret the bits.
            array = array.view(np.uint16).view(ml_dtypes.bfloat16)
        return array
    finally:
        # onnx.numpy_helper.to_array() populates raw_data for external tensors.
        # As a result, the subsequent onnx.save_model() attempts to rewrite
        # the existing external data file, which conflicts with the new 1.23
        # policy that only allows appending but not rewriting.
        # For more information, see https://github.com/onnx/onnx/issues/8471
        # Therefore, restore raw_data to its original state before saving.
        if not had_raw_data:
            tensor.ClearField("raw_data")
