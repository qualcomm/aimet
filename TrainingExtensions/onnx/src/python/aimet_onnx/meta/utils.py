# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause


"""Utilities for ONNX Connected Graph"""

from typing import Dict
from aimet_onnx.meta.connectedgraph import ConnectedGraph


ActivationTypes = ["Relu", "Clip", "Sigmoid", "Tanh", "PRelu", "Softmax"]


def get_module_act_func_pair(graph: ConnectedGraph) -> Dict[str, str]:
    """
    For given graph, returns dictionary of module to immediate following activation function if present

    Activation functions should be defined as nn.Modules in model and not as functional in the forward pass.

    :param graph: ConnectedGraph object
    :return: Dictionary of module name to activation function name
    """
    # Maps module to next following activation function else None
    module_act_func_pair = {}

    # Get all the ops
    all_ops = graph.get_all_ops()

    for op in all_ops.values():
        if op.output_ops:
            # Get the next op
            next_op = op.output_ops[0]
            # Get the appropriate activation function
            if next_op.type in ActivationTypes:
                module_act_func_pair[op.name] = next_op.type

    return module_act_func_pair
