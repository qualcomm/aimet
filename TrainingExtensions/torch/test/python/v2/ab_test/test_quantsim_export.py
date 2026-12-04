# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause


import pytest
import logging
import tempfile
import torch.nn
import copy
import contextlib
import os
import json
import onnx
from packaging import version

from aimet_torch.common import quantsim as quantsim_common
import aimet_torch.v2.nn as aimet_nn
from aimet_torch.v2.nn import QuantizationMixin
from aimet_torch.v2.quantization.affine import Quantize, QuantizeDequantize
from aimet_torch.v2.quantization.encoding_analyzer import MinMaxEncodingAnalyzer
from aimet_torch._base.nn.modules.custom import Add
from aimet_torch import elementwise_ops, onnx_utils
from aimet_torch.v2.quantsim import QuantizationSimModel
from aimet_torch.onnx_utils import OnnxExportApiArgs

from ..models_.models_to_test import (
    SimpleConditional,
    ModelWithTwoInputs,
    ModelWith5Output,
    SoftMaxAvgPoolModel,
    BasicConv2d,
)


@contextlib.contextmanager
def set_encoding_version(version):
    old_version = quantsim_common.encoding_version
    quantsim_common.encoding_version = version
    try:
        yield
    finally:
        quantsim_common.encoding_version = old_version


@contextlib.contextmanager
def set_export_to_onnx_direct(export_to_onnx_direct):
    old_value = onnx_utils.EXPORT_TO_ONNX_DIRECT
    onnx_utils.EXPORT_TO_ONNX_DIRECT = export_to_onnx_direct
    try:
        yield
    finally:
        onnx_utils.EXPORT_TO_ONNX_DIRECT = old_value


def _export_direct(sim, dummy_input):
    """Export sim with direct ONNX export; return the ONNX model and activation encoding names"""
    with set_export_to_onnx_direct(True), tempfile.TemporaryDirectory() as path:
        sim.export(path, "model", dummy_input)
        onnx_model = onnx.load(os.path.join(path, "model.onnx"))
        with open(os.path.join(path, "model.encodings")) as f:
            encodings = json.load(f)
    return onnx_model, {enc["name"] for enc in encodings["activation_encodings"]}


class ScatterNDConstantDataModel(torch.nn.Module):
    """ScatterND whose data input is a constant buffer; ScatterND exports to ~40 ONNX ops"""

    def __init__(self):
        super().__init__()
        self.register_buffer("data", torch.zeros(1, 4, 8, 8))
        self.reduce = elementwise_ops.Sum()
        self.reshape = elementwise_ops.Reshape()
        self.scatter = elementwise_ops.ScatterND()

    def forward(self, x, index):
        updates = self.reshape(self.reduce(x, dim=(2,), keepdim=False), [-1, 4, 1, 8])
        return self.scatter(self.data, index, updates)


class ConvPixelUnshuffleModel(torch.nn.Module):
    """PixelUnshuffle exports to several ONNX ops (Reshape, Transpose, Reshape)"""

    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(4, 4, 1)
        self.unshuffle = torch.nn.PixelUnshuffle(2)

    def forward(self, x):
        return self.unshuffle(self.conv(x))


class DummyModel(torch.nn.Module):
    def __init__(self, in_channels):
        super(DummyModel, self).__init__()
        self.conv1 = torch.nn.Conv2d(
            in_channels=in_channels, out_channels=10, kernel_size=3, padding=1
        )
        self.relu = torch.nn.ReLU()
        self.conv2 = torch.nn.Conv2d(10, 10, 3, padding=1)
        self.add = Add()
        self.softmax = torch.nn.Softmax(dim=1)

    def forward(self, x):
        x = self.conv1(x)
        x_resid = self.relu(x)
        x = self.conv2(x_resid)
        x = self.add(x, x_resid)
        return self.softmax(x)


export_args = {"opset_version": None, "input_names": None, "output_names": None}


class TestQuantsimOnnxExport:
    def test_onnx_export(self):
        export_args = OnnxExportApiArgs(
            opset_version=10, input_names=["input"], output_names=["output"]
        )
        input_shape = (1, 10, 32, 32)
        fname = "test_model"
        dummy_input = torch.randn(input_shape)
        model = DummyModel(in_channels=input_shape[1])
        sim_model = copy.deepcopy(model)
        for name, module in sim_model.named_children():
            quantized_module = QuantizationMixin.from_module(module)

            if name == "conv1":
                input_quantizer = QuantizeDequantize(
                    (),
                    bitwidth=8,
                    symmetric=False,
                    encoding_analyzer=MinMaxEncodingAnalyzer(()),
                )
                quantized_module.input_quantizers[0] = input_quantizer
            else:
                output_quantizer = QuantizeDequantize(
                    (),
                    bitwidth=8,
                    symmetric=False,
                    encoding_analyzer=MinMaxEncodingAnalyzer(()),
                )
                quantized_module.output_quantizers[0] = output_quantizer

            if hasattr(module, "weight"):
                weight_quantizer = QuantizeDequantize(
                    (),
                    bitwidth=4,
                    symmetric=True,
                    encoding_analyzer=MinMaxEncodingAnalyzer(()),
                )
                quantized_module.param_quantizers["weight"] = weight_quantizer

            setattr(sim_model, name, quantized_module)

        with aimet_nn.compute_encodings(sim_model):
            _ = sim_model(torch.randn(input_shape))

        with tempfile.TemporaryDirectory() as path:
            QuantizationSimModel.export_onnx_model_and_encodings(
                path,
                fname,
                model,
                sim_model,
                dummy_input=dummy_input,
                onnx_export_args=export_args,
                propagate_encodings=False,
                module_marker_map={},
                is_conditional=False,
                excluded_layer_names=None,
                quantizer_args=None,
            )

            file_path = os.path.join(path, fname + ".encodings")

            assert os.path.exists(file_path)

            with open(file_path) as f:
                encoding_dict = json.load(f)

        # Format is "/layer_name/OnnxType_{output/input}_{idx}"
        expected_act_keys = {
            "input",
            "/relu/Relu_output_0",
            "/conv2/Conv_output_0",
            "/add/Add_output_0",
            "output",
        }
        expected_param_keys = {"conv1.weight", "conv2.weight"}

        assert {
            encoding["name"] for encoding in encoding_dict["activation_encodings"]
        } == expected_act_keys
        assert {
            encoding["name"] for encoding in encoding_dict["param_encodings"]
        } == expected_param_keys

    # From: https://github.com/qualcomm/aimet/blob/ce3dafe75d81893cdb8b45ba8abf53a672c28187/TrainingExtensions/torch/test/python/test_quantizer.py#L2731
    def test_export_to_onnx_direct(self):
        model = ModelWithTwoInputs()
        sim_model = copy.deepcopy(model)
        dummy_input = (torch.rand(1, 1, 28, 28), torch.rand(1, 1, 28, 28))
        for name, module in sim_model.named_children():
            quantized_module = QuantizationMixin.from_module(module)

            if name == "conv1_a":
                input_quantizer = QuantizeDequantize(
                    (),
                    bitwidth=8,
                    symmetric=False,
                    encoding_analyzer=MinMaxEncodingAnalyzer(()),
                )
                quantized_module.input_quantizers[0] = input_quantizer

            output_quantizer = QuantizeDequantize(
                (),
                bitwidth=8,
                symmetric=False,
                encoding_analyzer=MinMaxEncodingAnalyzer(()),
            )
            quantized_module.output_quantizers[0] = output_quantizer

            if hasattr(module, "weight"):
                weight_quantizer = QuantizeDequantize(
                    (),
                    bitwidth=4,
                    symmetric=True,
                    encoding_analyzer=MinMaxEncodingAnalyzer(()),
                )
                quantized_module.param_quantizers["weight"] = weight_quantizer

            setattr(sim_model, name, quantized_module)

        with aimet_nn.compute_encodings(sim_model):
            _ = sim_model(*dummy_input)

        with tempfile.TemporaryDirectory() as temp_dir:
            onnx_utils.EXPORT_TO_ONNX_DIRECT = True
            QuantizationSimModel.export_onnx_model_and_encodings(
                temp_dir,
                "direct_onnx_export",
                model,
                sim_model,
                dummy_input,
                export_args,
                propagate_encodings=False,
            )
            onnx_utils.EXPORT_TO_ONNX_DIRECT = False
            QuantizationSimModel.export_onnx_model_and_encodings(
                temp_dir,
                "onnxsaver_export",
                model,
                sim_model,
                dummy_input,
                export_args,
                propagate_encodings=False,
            )

            with open(
                os.path.join(temp_dir, "direct_onnx_export.encodings")
            ) as direct_onnx_json:
                direct_onnx_encodings = json.load(direct_onnx_json)
            with open(
                os.path.join(temp_dir, "onnxsaver_export.encodings")
            ) as onnxsaver_json:
                onnxsaver_encodings = json.load(onnxsaver_json)

            assert len(direct_onnx_encodings["activation_encodings"]) == len(
                onnxsaver_encodings["activation_encodings"]
            )
            assert len(direct_onnx_encodings["param_encodings"]) == len(
                onnxsaver_encodings["param_encodings"]
            )
            direct_onnx_act_names = {
                encoding["name"]
                for encoding in direct_onnx_encodings["activation_encodings"]
            }
            onnxsaver_act_names = {
                encoding["name"]
                for encoding in onnxsaver_encodings["activation_encodings"]
            }
            assert direct_onnx_act_names != onnxsaver_act_names

    def test_encodings_propagation(self):
        """
        Test encodings are propagated correctly when more than
        one onnx node maps to the same torch module
        """
        with set_encoding_version("0.6.1"):
            export_args = OnnxExportApiArgs(
                opset_version=10, input_names=["input"], output_names=["output"]
            )
            pixel_shuffle = torch.nn.PixelShuffle(2)
            model = torch.nn.Sequential(pixel_shuffle)

            quantized_pixel_shuffle = QuantizationMixin.from_module(pixel_shuffle)
            quantized_pixel_shuffle.input_quantizers[0] = QuantizeDequantize(
                (),
                bitwidth=8,
                symmetric=False,
                encoding_analyzer=MinMaxEncodingAnalyzer(()),
            )
            quantized_pixel_shuffle.output_quantizers[0] = QuantizeDequantize(
                (),
                bitwidth=8,
                symmetric=False,
                encoding_analyzer=MinMaxEncodingAnalyzer(()),
            )
            sim_model = torch.nn.Sequential(quantized_pixel_shuffle)
            dummy_input = torch.randn(1, 4, 8, 8)

            with aimet_nn.compute_encodings(sim_model):
                _ = sim_model(dummy_input)

            # Save encodings
            with tempfile.TemporaryDirectory() as path:
                fname_no_prop = "encodings_propagation_false"
                fname_prop = "encodings_propagation_true"
                QuantizationSimModel.export_onnx_model_and_encodings(
                    path,
                    fname_no_prop,
                    model,
                    sim_model,
                    dummy_input=dummy_input,
                    onnx_export_args=export_args,
                    propagate_encodings=False,
                )
                QuantizationSimModel.export_onnx_model_and_encodings(
                    path,
                    fname_prop,
                    model,
                    sim_model,
                    dummy_input=dummy_input,
                    onnx_export_args=export_args,
                    propagate_encodings=True,
                )
                with open(os.path.join(path, fname_no_prop + ".encodings")) as f:
                    encoding_dict_no_prop = json.load(f)["activation_encodings"]
                with open(os.path.join(path, fname_prop + ".encodings")) as f:
                    encoding_dict_prop = json.load(f)["activation_encodings"]

            assert len(encoding_dict_no_prop) == 2
            assert len(encoding_dict_prop) == 4

            filtered_encoding_dict_prop = [
                {key: val}
                for key, val in encoding_dict_prop.items()
                if "scale" in val[0]
            ]
            assert len(filtered_encoding_dict_prop) == 2

    # From: https://github.com/qualcomm/aimet/blob/ce3dafe75d81893cdb8b45ba8abf53a672c28187/TrainingExtensions/torch/test/python/test_quantizer.py#L3733
    def test_multi_output_onnx_op(self):
        """
        Test mapping and exporting of output encodings for multiple output onnx op.
        """
        model = ModelWith5Output()
        dummy_input = torch.randn(1, 3, 224, 224)
        sim_model = copy.deepcopy(model)
        sim_model.cust = QuantizationMixin.from_module(sim_model.cust)
        sim_model.cust.input_quantizers[0] = QuantizeDequantize(
            (),
            bitwidth=8,
            symmetric=False,
            encoding_analyzer=MinMaxEncodingAnalyzer(()),
        )
        for i in range(1, 5):
            sim_model.cust.output_quantizers[i] = QuantizeDequantize(
                (),
                bitwidth=8,
                symmetric=False,
                encoding_analyzer=MinMaxEncodingAnalyzer(()),
            )

        with aimet_nn.compute_encodings(sim_model):
            _ = sim_model(dummy_input)

        with tempfile.TemporaryDirectory() as path:
            QuantizationSimModel.export_onnx_model_and_encodings(
                path,
                "module_with_5_output",
                model,
                sim_model,
                dummy_input,
                onnx_export_args=(onnx_utils.OnnxExportApiArgs(opset_version=11)),
                propagate_encodings=False,
            )
            with open(
                os.path.join(path, "module_with_5_output.encodings")
            ) as json_file:
                activation_encodings = json.load(json_file)["activation_encodings"]
                activation_encoding_names = {
                    encoding["name"] for encoding in activation_encodings
                }
                assert "7" not in activation_encoding_names
                assert set(["8", "9", "10", "11", "t.1"]).issubset(
                    activation_encoding_names
                )

    # From: https://github.com/qualcomm/aimet/blob/ce3dafe75d81893cdb8b45ba8abf53a672c28187/TrainingExtensions/torch/test/python/test_quantizer.py#L1935
    def test_mapping_encoding_for_torch_module_with_multiple_onnx_ops(self):
        """
        Test the input and output encoding map to input/output at subgraph level when a torch module generates
        multiple onnx ops i.e. a sub-graph
        """
        dummy_input = torch.randn(1, 4, 256, 512)
        model = SoftMaxAvgPoolModel()

        sim_model = copy.deepcopy(model)
        sim_model.sfmax = QuantizationMixin.from_module(sim_model.sfmax)
        sim_model.sfmax.input_quantizers[0] = QuantizeDequantize(
            (),
            bitwidth=8,
            symmetric=False,
            encoding_analyzer=MinMaxEncodingAnalyzer(()),
        )
        sim_model.sfmax.output_quantizers[0] = QuantizeDequantize(
            (),
            bitwidth=8,
            symmetric=False,
            encoding_analyzer=MinMaxEncodingAnalyzer(()),
        )

        sim_model.avgpool = QuantizationMixin.from_module(sim_model.avgpool)
        sim_model.avgpool.input_quantizers[0] = QuantizeDequantize(
            (),
            bitwidth=8,
            symmetric=False,
            encoding_analyzer=MinMaxEncodingAnalyzer(()),
        )
        sim_model.avgpool.output_quantizers[0] = QuantizeDequantize(
            (),
            bitwidth=8,
            symmetric=False,
            encoding_analyzer=MinMaxEncodingAnalyzer(()),
        )
        with aimet_nn.compute_encodings(sim_model):
            _ = sim_model(dummy_input)

        with tempfile.TemporaryDirectory() as path:
            QuantizationSimModel.export_onnx_model_and_encodings(
                path,
                "sfmaxavgpool_model",
                model,
                sim_model,
                dummy_input,
                export_args,
                propagate_encodings=False,
            )
            with open(
                os.path.join(path, "sfmaxavgpool_model" + ".encodings")
            ) as json_file:
                encoding_data = json.load(json_file)

        assert len(encoding_data["activation_encodings"]) == 3

    def test_multi_op_layer_input_encodings_not_misplaced(self, caplog):
        """
        Given: A ScatterND layer (exported as ~40 ONNX ops) whose data input is a constant buffer, so its
               3 input quantizers don't map one-to-one to the 2 tensors entering the layer from outside
        When: Exporting with direct ONNX export
        Then: No input encoding of the layer is written onto the index or updates tensors
        """

        x = torch.randn(1, 4, 8, 8)
        index = torch.tensor([[[[0, 0, 3]], [[0, 1, 3]], [[0, 2, 3]], [[0, 3, 3]]]])
        sim = QuantizationSimModel(
            ScatterNDConstantDataModel().eval(),
            (x, index),
            default_output_bw=16,
            default_param_bw=8,
        )
        assert sim.model.scatter.input_quantizers[0] is not None
        sim.compute_encodings(lambda m: m(x, index))

        with caplog.at_level(logging.WARNING):
            onnx_model, act_names = _export_direct(sim, (x, index))

        (reshape_node,) = [
            n for n in onnx_model.graph.node if n.name == "/reshape/Reshape"
        ]
        updates = reshape_node.output[0]
        index_input = onnx_model.graph.input[1].name
        assert updates not in act_names
        assert index_input not in act_names
        # Output encoding of the layer is still exported
        (scatter_node,) = [
            n for n in onnx_model.graph.node if n.name == "/scatter/ScatterND"
        ]
        assert scatter_node.output[0] in act_names
        assert "Skipping input encodings of layer: scatter" in caplog.text

    def test_multi_op_layer_single_input_encoding(self):
        """
        Given: A PixelUnshuffle layer that exports to several ONNX ops (Reshape, Transpose, Reshape) with one
               input from outside the layer
        When: Exporting with direct ONNX export
        Then: The layer's input encoding is written onto that input tensor
        """

        x = torch.randn(1, 4, 8, 8)
        sim = QuantizationSimModel(ConvPixelUnshuffleModel().eval(), x)
        sim.model.conv.output_quantizers[0] = None
        sim.model.unshuffle.input_quantizers[0] = QuantizeDequantize(
            (), bitwidth=8, symmetric=False
        )
        sim.compute_encodings(lambda m: m(x))

        onnx_model, act_names = _export_direct(sim, x)
        unshuffle_ops = [
            n for n in onnx_model.graph.node if n.name.startswith("/unshuffle/")
        ]
        assert len(unshuffle_ops) > 1
        (conv_node,) = [n for n in onnx_model.graph.node if n.name == "/conv/Conv"]
        assert conv_node.output[0] in act_names

    @torch.no_grad()
    @pytest.mark.skipif(
        version.parse(torch.__version__) >= version.parse("2.1.2"),
        reason="Results in RuntimeError when exporting, needs further debugging.",
    )
    def test_conditional_export(self):
        """Test exporting a model with conditional paths"""
        model = SimpleConditional()
        model.eval()
        inp = torch.randn(1, 3)
        true_tensor = torch.tensor([1])
        false_tensor = torch.tensor([0])

        def forward_callback(model, _):
            model(inp, true_tensor)
            model(inp, false_tensor)

        qsim = QuantizationSimModel(model, dummy_input=(inp, true_tensor))
        qsim.compute_encodings(forward_callback, None)

        with aimet_nn.compute_encodings(qsim.model):
            forward_callback(qsim.model, None)

        with tempfile.TemporaryDirectory() as path:
            qsim._export_conditional(
                path,
                "simple_cond",
                dummy_input=(inp, false_tensor),
                forward_pass_callback=forward_callback,
                forward_pass_callback_args=None,
            )

            with open(os.path.join(path, "simple_cond.encodings")) as f:
                encodings = json.load(f)
                # verifying the encoding against default eAI HW cfg
                # activation encodings -- input, linear1 out, prelu1 out, linear2 out, prelu2 out, softmax out
                assert 6 == len(encodings["activation_encodings"])
                # param encoding -- linear 1 & 2 weight, prelu 1 & 2 weight
                assert 4 == len(encodings["param_encodings"])

        expected_encoding_keys = {
            "/linear1/Add_output_0",
            "/linear2/Add_output_0",
            "/prelu1/CustomMarker_1_output_0",
            "/prelu2/PRelu_output_0",
            "/softmax/CustomMarker_1_output_0",
            "_input.1",
        }
        assert encodings["activation_encodings"].keys() == expected_encoding_keys

    @pytest.mark.parametrize("quantizer_cls", [QuantizeDequantize, Quantize])
    @pytest.mark.parametrize("rounding_dtype", [torch.float32, torch.float64])
    def test_exported_weight(self, quantizer_cls, rounding_dtype):
        """
        Test to check if the exported weight remains unchanged after quantization,
        regardless of the rounding method used.
        """
        model = BasicConv2d(kernel_size=3)
        dummy_input = torch.randn(2, 64, 8, 8)
        param_bitwidth = 8

        # Set model weight to odd numbers so that quantized weights fall between rounding border
        with torch.no_grad():
            model.conv.weight.data = (
                torch.randint(-127, 127, model.conv.weight.shape, dtype=torch.float32)
                * 2
                + 1
            )

        sim = QuantizationSimModel(model, dummy_input, default_param_bw=param_bitwidth)

        # Replace param quantizer with param quantizer of parametrized type
        param_q = sim.model.conv.param_quantizers["weight"]
        sim.model.conv.param_quantizers["weight"] = quantizer_cls(
            param_q.shape, param_q.qmin, param_q.qmax, param_q.symmetric
        )
        sim.compute_encodings(lambda model, _: model(dummy_input), None)

        # Adjust delta of the weight quantizer so that quantized weights fall between rounding border
        sim.model.conv.param_quantizers["weight"].set_range(
            torch.tensor(-255.0), torch.tensor(255.0)
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            conv_weights = []

            # Gather weights from exported .pth file
            sim.export(tmp_dir, "model_for_weight_export", dummy_input)
            exported_model = torch.load(
                os.path.join(tmp_dir, "model_for_weight_export.pth"),
                weights_only=False,
            )
            conv_weights.append(exported_model.conv.weight.detach())

            # Gather weights from exported .onnx file
            onnx_model = onnx.load(
                os.path.join(tmp_dir, "model_for_weight_export.onnx")
            )
            for tensor in onnx_model.graph.initializer:
                if tensor.name == "conv.weight":
                    conv_weights.append(
                        torch.tensor(onnx.numpy_helper.to_array(tensor))
                    )
                    break
            else:
                assert False, "Cannot find conv weight inside ONNX model"

            # Check exported weight remains unchanged after quantization,
            # regardless of the rounding method used.
            for conv_weight in conv_weights:
                delta = sim.model.conv.param_quantizers["weight"].get_scale()
                assert torch.all((conv_weight - model.conv.weight).abs() < delta)

                default_quant_result = torch.round(conv_weight / delta)
                conv_weight = conv_weight.to(rounding_dtype)
                delta = delta.to(rounding_dtype)
                assert torch.equal(
                    default_quant_result,
                    torch.trunc(conv_weight / delta + torch.sign(conv_weight) * 0.5).to(
                        torch.float32
                    ),
                )

    def test_export_apply_param_qdq(self, caplog):
        """
        Given: A quantsim model whose weight does not sit exactly on the
               quantization grid
        """
        model = BasicConv2d(kernel_size=3)
        dummy_input = torch.randn(2, 64, 8, 8)
        sim = QuantizationSimModel(model, dummy_input, default_param_bw=8)
        sim.compute_encodings(lambda m, _: m(dummy_input), None)

        orig_weight = sim.model.conv.weight.as_subclass(torch.Tensor).clone()

        # The aimet "Quant" logger does not propagate to the root logger, so
        # attach caplog's handler to it directly to capture warnings.
        quant_logger = logging.getLogger("Quant")

        def _export(tmp_dir, prefix, *, apply_param_qdq):
            caplog.clear()
            quant_logger.addHandler(caplog.handler)
            try:
                sim.export(
                    tmp_dir, prefix, dummy_input, apply_param_qdq=apply_param_qdq
                )
            finally:
                quant_logger.removeHandler(caplog.handler)
            # A warning is logged iff the debugging opt-out is used
            assert ("apply_param_qdq=False" in caplog.text) == (not apply_param_qdq)
            onnx_model = onnx.load(os.path.join(tmp_dir, prefix + ".onnx"))
            weight = next(
                onnx.numpy_helper.to_array(tensor)
                for tensor in onnx_model.graph.initializer
                if tensor.name == "conv.weight"
            )
            with open(os.path.join(tmp_dir, prefix + ".encodings")) as f:
                encodings = json.load(f)
            return torch.from_numpy(weight), encodings

        with tempfile.TemporaryDirectory() as tmp_dir:
            """
            When: Export with apply_param_qdq=True (default)
            Then: The exported weight is quantize-dequantized (grid-aligned),
                  so it differs from the original float weight
            """
            qdq_weight, qdq_encodings = _export(
                tmp_dir, "with_qdq", apply_param_qdq=True
            )
            weight_qtzr = sim.model.conv.param_quantizers["weight"]
            expected_qdq = (
                weight_qtzr(orig_weight).dequantize().as_subclass(torch.Tensor)
            )
            assert torch.allclose(qdq_weight, expected_qdq)
            assert not torch.allclose(qdq_weight, orig_weight)

            """
            When: Export with apply_param_qdq=False
            Then: The exported weight equals the original float weight
            """
            fp_weight, fp_encodings = _export(tmp_dir, "no_qdq", apply_param_qdq=False)
            assert torch.allclose(fp_weight, orig_weight)

            """
            Then: The exported encodings are identical regardless of
                  apply_param_qdq (quantization info lives in the .encodings
                  file, not the weight initializers)
            """
            assert qdq_encodings == fp_encodings
