# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

"""
Shared helpers for onnx-ir based QuantizeLinear/DequantizeLinear cleanup passes.
"""

import numpy as np
import onnx_ir


def _get_const_value(value: onnx_ir.Value | None) -> np.ndarray | None:
    """Get constant value from an onnx-ir Value."""
    if value is None:
        return None
    const = onnx_ir.convenience.get_const_tensor(value)
    if const is None:
        return None
    return const.numpy()


def _qdq_nodes_equal(node1: onnx_ir.Node, node2: onnx_ir.Node) -> bool:
    """
    Check if two QuantizeLinear or DequantizeLinear nodes have equal parameters.

    Compares all attributes (axis, block_size, output_dtype, saturate, etc.) and
    input values (scale, zero_point).
    """
    # Compare all attributes - onnx_ir.Attr has __eq__ defined
    if set(node1.attributes.keys()) != set(node2.attributes.keys()):
        return False
    for key in node1.attributes:
        if node1.attributes[key] != node2.attributes[key]:
            return False

    # Compare scale (input[1])
    scale1 = _get_const_value(node1.inputs[1]) if len(node1.inputs) > 1 else None
    scale2 = _get_const_value(node2.inputs[1]) if len(node2.inputs) > 1 else None
    if scale1 is None and scale2 is None:
        pass
    elif scale1 is None or scale2 is None:
        return False
    elif not np.array_equal(scale1, scale2):
        return False

    # Compare zero_point (input[2])
    zp1 = _get_const_value(node1.inputs[2]) if len(node1.inputs) > 2 else None
    zp2 = _get_const_value(node2.inputs[2]) if len(node2.inputs) > 2 else None
    if zp1 is None and zp2 is None:
        pass
    elif zp1 is None or zp2 is None:
        # One has zero_point, other doesn't - they might still be equal if zp is 0
        if zp1 is not None and not np.all(zp1 == 0):
            return False
        if zp2 is not None and not np.all(zp2 == 0):
            return False
    elif not np.array_equal(zp1, zp2):
        return False

    return True
