# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause


"""Utilities for Adaround ONNX"""

from typing import Dict
from collections import defaultdict
import onnx
import onnx_ir
import torch
from packaging import version

from aimet_onnx import QuantizationSimModel

# pylint: disable=no-name-in-module, ungrouped-imports

# The following modules with weights are supported by Adaround
AdaroundSupportedModules = ["Conv", "ConvTranspose", "MatMul", "Gemm"]
ACTIVATION_MAP = {
    "Relu": torch.nn.ReLU(),
    "PRelu": torch.nn.PReLU(),
    "Tanh": torch.nn.Tanh(),
    "Clip": torch.nn.ReLU6(),
    "Sigmoid": torch.nn.Sigmoid(),
    "Softmax": torch.nn.Softmax(),
}


class ModuleInfo:
    """Class object containing information about a module"""

    def __init__(self):
        self.params = {}
        self.inputs = []
        self.outputs = []
        self.type = None
        self.attributes = None
        self.transposed_params = False


class ModelData:
    """
    Class to collect data for each module of a class
    """

    def __init__(self, quant_sim: QuantizationSimModel):
        """
        :param quant_sim: quantization sim model object
        """
        self.quant_sim = quant_sim
        self.module_to_info = {}
        self._populate_model_data()

    def _populate_model_data(self):
        for op in self.quant_sim.connected_graph.ordered_ops:
            self.module_to_info[op.name] = ModuleInfo()
            if op.type in AdaroundSupportedModules:
                self.module_to_info[op.name].type = op.type
                self.module_to_info[op.name].transposed_params = op.transposed_params
            for param, param_type in op.parameters.values():
                self.module_to_info[op.name].params[param_type] = param
        for node in onnx_ir.to_proto(self.quant_sim.ir_model).graph.node:
            if node.name in self.module_to_info:
                module_info = self.module_to_info[node.name]
                if module_info.type in AdaroundSupportedModules:
                    module_info.attributes = node.attribute
                param = {param.name for param in module_info.params.values()}
                for input_name in node.input:
                    if input_name not in param:
                        module_info.inputs.append(input_name)
                for output_name in node.output:
                    module_info.outputs.append(output_name)


def read_attributes_for_op(module_info: ModuleInfo) -> Dict:
    """
    For every op populate it's attributes

    :param module_info: Information about each module
    :return attributes
    """
    attributes = defaultdict(None)
    module_info_attribute = module_info.attributes
    if module_info.type in ["Conv", "ConvTranspose"]:
        for attribute in module_info_attribute:
            if attribute.name == "dilations":
                attributes["dilations"] = list(attribute.ints)
            elif attribute.name == "pads":
                attributes["pads"] = list(attribute.ints)
            elif attribute.name == "strides":
                attributes["strides"] = list(attribute.ints)
            elif attribute.name == "group":
                attributes["group"] = attribute.i
    return attributes


def apply_activation_fn(
    activation_fn: str, activation_tensor: torch.Tensor
) -> torch.Tensor:
    """
    Given the input tensor, apply the activation function

    :param activation_fn: activation function to be applied. If None, no activation function is applied
    :param activation_tensor: input tensor to be passed through the activation function
    :return: output tensor
    """
    module = ACTIVATION_MAP.get(activation_fn)
    if module:
        module = module.to(activation_tensor.device)
        return module(activation_tensor)
    else:
        return activation_tensor
