# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause


from collections import defaultdict
import contextlib
import copy
import io
import itertools
import json
import logging
import os
import tempfile
import tracemalloc
from unittest.mock import patch
from functools import partial
import pathlib
import time
import random
import sys
from typing import Callable, Dict

from onnx.external_data_helper import uses_external_data, _get_all_tensors
import onnx.numpy_helper
import torch
import torch.nn.functional as F
import ml_dtypes
import numpy as np
from onnx import load_model
import onnx
import onnx_ir
import onnxruntime as ort
from onnxruntime.quantization.onnx_model import ONNXModel
from onnxscript.version_converter import _c_api_utils as onnxscript_c_api
from onnxscript.version_converter._version_converter import (
    SUPPORTED_MIN_ONNX_OPSET as ONNXSCRIPT_MIN_OPSET,
)
import pytest

from aimet_onnx.common import libpymo
from aimet_onnx.common.defs import (
    QuantScheme,
    QuantizationDataType,
    EncodingType,
    qtype,
)
from aimet_onnx.common.onnx._utils import (
    _convert_version_ir,
    _convert_version_with_external_weights,
    _derive_data_movement_op_encodings,
    _remove_onnx_qdq_nodes,
)
from aimet_onnx.common.quantsim import VALID_ENCODING_VERSIONS
from aimet_onnx.common.quantsim_config.utils import (
    get_path_for_per_channel_config,
    get_path_for_per_tensor_config,
)
from aimet_onnx import ir_utils
from aimet_onnx.meta.connectedgraph import ConnectedGraph
from aimet_onnx.meta.operations import Op
from aimet_onnx.quantsim import (
    QuantizationSimModel,
    encodings_to_onnx_qdq,
    load_encodings_to_sim,
    set_blockwise_quantization_for_weights,
    _apply_constraints,
    clamp_activation_encodings,
    set_grouped_blockwise_quantization_for_weights,
    _INT32_MINIMUM_SCALE,
    _get_all_constants_ir,
    set_lpbq_for_params,
    set_param_type,
    _ENCODING_LOADERS,
    _ENCODING_SECTIONS,
    _validate_encodings,
    _low_memory_ort_sessions_enabled,
    _with_low_memory_cuda_options,
    _quantize_subgraphs_enabled,
)
from aimet_onnx.common.defs import QTYPE_ALIASES
import aimet_onnx
from aimet_onnx.qc_quantize_op import (
    OpMode,
    LPBQScaleQuantizer,
    QcQuantizeOp,
)
from aimet_onnx.utils import (
    make_dummy_input,
    get_node_attribute,
    duplicate_shared_initializers,
    OrtInferenceSession,
)
from aimet_onnx import int8
from aimet_onnx._encoding import EncodingBase, AffineEncoding
from aimet_onnx.defs import QSpec, PerChannel, PerTensor, Blockwise, LPBQ
from .models import models_for_tests, test_models
from .models.models_for_tests import (
    batchnorm_model,
    batchnorm_model_constants,
    BNAfterConv,
    build_dummy_model,
    conv_relu,
    conv_with_dynamic_weight_static_bias,
    custom_add_model,
    depthwise_transposed_conv_model,
    elementwise_op_model,
    instance_norm_model,
    layernorm_model,
    linear_split_into_matmul_add,
    model_with_split_matmul,
    multi_input_with_constant_model,
    multi_output_model,
    reshape_with_multiple_consumers,
    single_residual_model,
    SingleResidual,
    standalone_batchnorm,
    standalone_batchnorm_constants,
    standalone_gemm,
    standalone_groupnorm,
    standalone_instancenorm,
    standalone_layernorm,
    transposed_conv_model,
    _convert_to_onnx,
    make_model,
    unfusable_matmul_add,
    sigmoid_add_concat_model,
)
from .utils import tmp_dir, patch_fuse_supergroups
from .models.onnx_qdq_models import (
    qdq_relu_cast_qdq,
    qdq_relu_identity_qdq,
    qdq_relu_transpose_qdq,
    split_qdq,
    concat_qdq,
    transpose_multi_consumer,
    identity_tree,
    back_to_back_qdq_pairs,
)
from aimet_onnx.graph_passes.fusions import fuse_supergroups, is_fused_supergroup

CPU_PROVIDERS = ["CPUExecutionProvider"]
CUDA_PROVIDERS = ["CUDAExecutionProvider", "CPUExecutionProvider"]

# FP8 formats simulated by quantize-dequantize, paired with the largest finite value each
# can represent. The max representable value sets the scale, so it is what tells the two
# formats apart at the encoding level.
FP8_PRECISIONS_AND_MAX_REPRESENTABLE = [
    ("float8e4m3fn", 448.0),
    ("float8e5m2", 57344.0),
]
FP8_PRECISIONS = [precision for precision, _ in FP8_PRECISIONS_AND_MAX_REPRESENTABLE]


@contextlib.contextmanager
def _seeded_rng(seed=0):
    """Make randomized test setup deterministic without leaking RNG state."""
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.random.get_rng_state()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.random.set_rng_state(torch_state)


def _compare_encodings(dst, src):
    return (
        dst.min == src.min
        and dst.max == src.max
        and dst.delta == src.delta
        and dst.offset == src.offset
    )


def _encodings_by_name(encodings: dict, encoding_version: str) -> dict:
    """Flatten an exported encodings file into ``{tensor name: encoding}``."""
    if encoding_version in ("2.0.0", "2.1.0"):
        return {enc["name"]: enc for enc in encodings["encodings"]}
    return {
        enc["name"]: enc
        for section in ("param_encodings", "activation_encodings")
        for enc in encodings[section]
    }


def _is_lpbq_2_x(encoding: dict) -> bool:
    """
    Whether a 2.x encoding is LPBQ: per_channel_float_scale in 2.0.0, a y_scale holding the
    quantized block scales in 2.1.0.
    """
    return "per_channel_float_scale" in encoding or isinstance(
        encoding.get("y_scale"), dict
    )


def _scales(encoding: dict, scale_key: str) -> np.ndarray:
    """Per-channel (or per-tensor) scales of one exported encoding, as a flat array."""
    return np.asarray(encoding[scale_key], dtype=np.float64).ravel()


def _default_callback(session):
    session.run(
        None,
        {
            t.name: np.random.randn(*t.shape).astype(np.float32)
            for t in session.get_inputs()
        },
    )


def _default_callback_with_args(session, args):
    session.run(
        None,
        {
            t.name: np.random.randn(*t.shape).astype(np.float32)
            for t in session.get_inputs()
        },
    )


def _get_tensor_dtypes(model: onnx.ModelProto):
    _to_np_dtype = onnx.helper.tensor_dtype_to_np_dtype
    inferred_model = onnx.shape_inference.infer_shapes(model)
    act_dtypes = {
        vi.name: _to_np_dtype(vi.type.tensor_type.elem_type)
        for vi in itertools.chain(
            inferred_model.graph.value_info,
            inferred_model.graph.input,
            inferred_model.graph.output,
        )
    }
    param_dtypes = {
        t.name: _to_np_dtype(t.data_type) for t in inferred_model.graph.initializer
    }
    return act_dtypes | param_dtypes


def _has_aimet_supergroups(model: onnx.ModelProto):
    return any(is_fused_supergroup(node) for node in model.graph.node)


def _fuse_all_supergroups(model: onnx.ModelProto):
    if isinstance(model, ONNXModel):
        return ONNXModel(_fuse_all_supergroups(model.model))

    ir_model = onnx_ir.from_proto(model)
    fuse_supergroups(
        ir_model, patterns=["MatmulAdd", "LayerNormalization", "RMSNormalization"]
    )
    return onnx_ir.to_proto(ir_model)


class DummyModel(SingleResidual):
    """
    Model
    """

    def __init__(self):
        super().__init__()
        # change padding size to 0, onnxruntime only support input size is the factor of output size for pooling
        self.conv4 = torch.nn.Conv2d(
            32, 8, kernel_size=2, stride=2, padding=0, bias=True
        )
        # TODO
        # remove bn layer for currently not supporting non-4 dim param tensors
        del self.bn1
        del self.bn2

    def forward(self, inputs):
        x = self.conv1(inputs)
        # TODO
        # remove bn layer for currently not supporting non-4 dim param tensors
        # x = self.bn1(x)
        x = self.relu1(x)
        x = self.maxpool(x)

        # Save the output of MaxPool as residual.
        residual = x

        x = self.conv2(x)
        # TODO
        # remove bn layer for currently not supporting non-4 dim param tensors
        # x = self.bn2(x)
        x = self.relu2(x)
        x = self.conv3(x)

        # Add the residual
        # AdaptiveAvgPool2d is used to get the desired dimension before adding.
        residual = self.conv4(residual)
        residual = self.ada(residual)
        x += residual
        x = self.relu3(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)

        return x


class TestQuantSim:
    """Tests for QuantizationSimModel"""

    def test_insert_quantize_op_nodes(self, tmp_dir):
        """Test to insert qc quantize op to the graph"""
        model = build_dummy_model()
        sim = QuantizationSimModel(model, path=tmp_dir)
        assert len(sim.model.nodes()) == 14

        # Quantizers are placed right after their producers, keeping the graph topologically sorted
        node_ls = [node.op_type for node in sim.model.nodes()]
        assert node_ls == ["QcQuantizeOp"] * 5 + [
            "Conv",
            "QcQuantizeOp",
            "Relu",
            "QcQuantizeOp",
            "MaxPool",
            "QcQuantizeOp",
            "Flatten",
            "Gemm",
            "QcQuantizeOp",
        ]

        # Check if qc quantize op node is correctly connect to the corresponding onnx node
        assert (
            sim.model.find_node_by_name(
                "QcQuantizeOp_input", [], sim.model.graph()
            ).output[0]
            == sim.model.find_node_by_name("conv", [], sim.model.graph()).input[0]
        )
        # Check if op_mode is set correctly for each qc quantize op node
        qc_quantize_op_dict = sim.get_qc_quantize_op()
        for name in sim.param_names:
            assert qc_quantize_op_dict[name].op_mode == OpMode.oneShotQuantizeDequantize
        for name in sim.activation_names:
            assert qc_quantize_op_dict[name].op_mode == OpMode.updateStats

    def test_sort_quantizer_nodes(self, tmp_dir):
        """A sim of a topologically sorted model"""
        model = build_dummy_model()
        sim = QuantizationSimModel(model, path=tmp_dir)
        other_nodes = [
            node for node in sim.ir_model.graph if node.op_type != "QcQuantizeOp"
        ]

        # Flatten output "6" has no quantizer. The new quantizer is placed right after its producer "flatten"
        sim._insert_quantizer("6", is_param=False)
        names = [node.name for node in list(sim.ir_model.graph)]
        assert names[names.index("flatten") + 1] == "QcQuantizeOp_6"
        sim._rebuild_session()

        """
        When: A quantizer is inserted after construction and the session is rebuilt
        Then: 1) The quantizer is moved right after the producer of its input
              2) The other nodes are the same objects, in the same order
        """
        assert [node.name for node in list(sim.ir_model.graph)[-4:]] == [
            "flatten",
            "QcQuantizeOp_6",
            "fc",
            "QcQuantizeOp_output",
        ]
        sorted_other_nodes = [
            node for node in sim.ir_model.graph if node.op_type != "QcQuantizeOp"
        ]
        assert len(sorted_other_nodes) == len(other_nodes)
        assert all(a is b for a, b in zip(sorted_other_nodes, other_nodes))
        sim.session.run(
            None, {"input": np.random.rand(1, 3, 32, 32).astype(np.float32)}
        )

    def test_sort_quantizer_nodes_keeps_connected_graph_nodes(self, tmp_dir):
        """Given: Two sims of the same model"""
        sim = QuantizationSimModel(build_dummy_model(), path=tmp_dir)
        sim._sort_quantizer_nodes()
        ort_sim = QuantizationSimModel(build_dummy_model(), path=tmp_dir)
        ONNXModel(ort_sim.model.model).topological_sort()

        """
        When: One is sorted with _sort_quantizer_nodes, the other with ONNXModel.topological_sort
        Then: A quantizer inserted afterwards is wired to the consumers in the model, whichever
              sort ran
        """

        # Flatten output "6" has no quantizer
        for s in (sim, ort_sim):
            s._insert_quantizer("6", is_param=False)
            (fc,) = [node for node in s.model.graph().node if node.name == "fc"]
            assert fc.input[0] == "6_updated"

    def test_create_quantsim_dynamic_batch_size(self, tmp_dir):
        """Test to insert qc quantize op to the graph"""
        model = BNAfterConv()
        inputs = torch.randn((2, 10, 24, 24))
        torch.onnx.export(
            model,
            inputs,
            os.path.join(tmp_dir, "dummy_model.onnx"),
            training=torch.onnx.TrainingMode.PRESERVE,
            opset_version=12,
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={
                "input": {0: "batch_size"},
                "output": {0: "batch_size"},
            },
            dynamo=False,
        )
        onnx_model = load_model(os.path.join(tmp_dir, "dummy_model.onnx"))
        dummy_input = make_dummy_input(onnx_model)
        sim = QuantizationSimModel(onnx_model, path=tmp_dir)
        sim.session.run(None, dummy_input)

    @pytest.mark.parametrize("with_context_manager", (True, False))
    def test_compute_encodings(self, with_context_manager, tmp_dir):
        """Test to perform compute encodings"""
        model = build_dummy_model()
        sim = QuantizationSimModel(model, path=tmp_dir)

        for quantizer in sim.qc_quantize_op_dict:
            sim.qc_quantize_op_dict[quantizer].enabled = True

        for name, qc_op in sim.get_qc_quantize_op().items():
            assert not qc_op.is_initialized()

        inputs = [make_dummy_input(model) for _ in range(5)]

        if with_context_manager:
            with aimet_onnx.compute_encodings(sim):
                for item in inputs:
                    sim.session.run(None, item)
        else:
            sim.compute_encodings(inputs)

        for name, qc_op in sim.get_qc_quantize_op().items():
            assert qc_op.get_encodings()[0].bw == 8

        for name, qc_op in sim.get_qc_quantize_op().items():
            assert qc_op.is_initialized()
            assert qc_op.op_mode == OpMode.quantizeDequantize

    def test_compute_encodings_restores_quantizer_state_on_exception(self):
        model = build_dummy_model()
        sim = QuantizationSimModel(model)
        inputs = make_dummy_input(model)
        sim.compute_encodings([inputs])

        expected_states = {
            name: (qc_op.op_mode, qc_op.get_encodings())
            for name, qc_op in sim.qc_quantize_op_dict.items()
            if qc_op.enabled
        }
        expected_outputs = sim.session.run(None, inputs)

        def failing_callback(session):
            session.run(None, inputs)
            raise RuntimeError("Calibration failed")

        with pytest.raises(RuntimeError, match="Calibration failed"):
            sim.compute_encodings(failing_callback)

        for name, (expected_mode, expected_encodings) in expected_states.items():
            qc_op = sim.qc_quantize_op_dict[name]
            assert qc_op.op_mode == expected_mode
            actual_encodings = qc_op.get_encodings()
            assert len(actual_encodings) == len(expected_encodings)
            assert all(
                _compare_encodings(actual, expected)
                for actual, expected in zip(actual_encodings, expected_encodings)
            )

        actual_outputs = sim.session.run(None, inputs)
        for actual, expected in zip(actual_outputs, expected_outputs):
            np.testing.assert_array_equal(actual, expected)

    def test_compute_encodings_nested_context(self):
        model = build_dummy_model()
        sim = QuantizationSimModel(model)
        inputs = make_dummy_input(model)

        with aimet_onnx.compute_encodings(sim):
            sim.session.run(None, inputs)
            with aimet_onnx.compute_encodings(sim):
                sim.session.run(None, inputs)

            for name, qc_op in sim.qc_quantize_op_dict.items():
                if not qc_op.enabled:
                    continue
                expected_mode = (
                    OpMode.updateStats
                    if name in sim.activation_names
                    else OpMode.quantizeDequantize
                )
                assert qc_op.op_mode == expected_mode

        for qc_op in sim.qc_quantize_op_dict.values():
            if qc_op.enabled:
                assert qc_op.is_initialized()
                assert qc_op.op_mode == OpMode.quantizeDequantize

    def test_compute_encodings_with_non_lennable_iterator(self):
        model = build_dummy_model()

        class DataIterator:
            def __init__(self):
                self.iter = 0

            def __iter__(self):
                return self

            def __next__(self):
                if self.iter < 5:
                    self.iter += 1
                    return make_dummy_input(model)
                raise StopIteration()

            def __len__(self):
                raise NotImplementedError()

        sim = QuantizationSimModel(model)
        sim.compute_encodings(DataIterator())
        for quantizer in sim.qc_quantize_op_dict.values():
            if quantizer.enabled:
                assert quantizer.is_initialized()

    @pytest.mark.parametrize(
        "args, kwargs",
        (
            ((_default_callback_with_args, None), {}),
            ((_default_callback_with_args,), {"forward_pass_callback_args": None}),
            (
                (),
                {
                    "forward_pass_callback": _default_callback_with_args,
                    "forward_pass_callback_args": None,
                },
            ),
        ),
    )
    def test_compute_encodings_deprecation_warnings(self, args, kwargs):
        model = build_dummy_model()

        sim = QuantizationSimModel(
            copy.deepcopy(model), providers=["CPUExecutionProvider"]
        )
        # Enable all quantizers
        for quantizer in sim.qc_quantize_op_dict:
            sim.qc_quantize_op_dict[quantizer].enabled = True

        # Compute encodings should raise deprecation warning
        with pytest.warns(DeprecationWarning):
            sim.compute_encodings(*args, **kwargs)

        # Assert that all quantizers are initialized
        for name, qc_op in sim.get_qc_quantize_op().items():
            assert qc_op.is_initialized()

    @pytest.mark.parametrize(
        "args, kwargs",
        (
            (
                ([make_dummy_input(build_dummy_model())],),
                {"forward_pass_callback": _default_callback},
            ),  # Inputs and callback provided
            (
                (_default_callback,),
                {"inputs": [make_dummy_input(build_dummy_model())]},
            ),  # Inputs and callback provided
            (
                ([make_dummy_input(build_dummy_model())], None),
                {},
            ),  # Inputs and callback args provided
            (
                ([make_dummy_input(build_dummy_model())],),
                {"forward_pass_callback_args": None},
            ),  # Inputs and callback args provided
            (
                ([make_dummy_input(build_dummy_model())],),
                {"argname": None},
            ),  # Inputs and unknown kwarg passed
            (
                ([make_dummy_input(build_dummy_model())],),
                {"inputs": [make_dummy_input(build_dummy_model())]},
            ),  # inputs provided twice
            (
                (_default_callback,),
                {"forward_pass_callback": _default_callback},
            ),  # Callback passed twice
            (
                (_default_callback_with_args, None),
                {"forward_pass_callback_args": None},
            ),  # Too many arguments
            (
                (),
                {"forward_pass_callback_args": None},
            ),  # Neither inputs nor callback provided
            ((0,), {}),  # Non-iterable or callback first arg
        ),
    )
    def test_compute_encodings_unsupported_signatures(self, args, kwargs):
        model = build_dummy_model()
        sim = QuantizationSimModel(copy.deepcopy(model))

        # Compute encodings should raise TypeError for unsupported signatures
        with pytest.raises(TypeError):
            sim.compute_encodings(*args, **kwargs)

    def test_export_model_with_quant_args(self, tmp_dir):
        """Test to export encodings and model"""
        model = build_dummy_model()
        sim = QuantizationSimModel(
            model,
            activation_type="int16",
            param_type="int16",
            quant_scheme=QuantScheme.post_training_tf,
        )

        for quantizer in sim.qc_quantize_op_dict:
            sim.qc_quantize_op_dict[quantizer].enabled = True

        def dummy_callback(session):
            session.run(None, make_dummy_input(model))

        sim.compute_encodings(dummy_callback)
        sim.export(tmp_dir, "quant_sim_model_with_quant_args")
        with open(
            os.path.join(tmp_dir, "quant_sim_model_with_quant_args.encodings")
        ) as json_file:
            encoding_data = json.load(json_file)

        assert "quantizer_args" in encoding_data
        quantizer_args = encoding_data["quantizer_args"]
        assert quantizer_args["activation_bitwidth"] == 16
        assert quantizer_args["param_bitwidth"] == 16
        assert quantizer_args["per_channel_quantization"]
        assert quantizer_args["quant_scheme"] == QuantScheme.post_training_tf.name
        assert quantizer_args["dtype"] == "int"
        assert "is_symmetric" in quantizer_args

    @pytest.mark.parametrize("fuse_supergroups", (True, False))
    @pytest.mark.parametrize("export_model", (True, False))
    def test_export_model(self, export_model, fuse_supergroups, tmp_dir):
        """Test to export encodings and model"""
        model = build_dummy_model()
        if fuse_supergroups:
            model = _fuse_all_supergroups(model)

        dummy_input = make_dummy_input(model)
        sim = QuantizationSimModel(model)

        for quantizer in sim.qc_quantize_op_dict:
            sim.qc_quantize_op_dict[quantizer].enabled = True

        def dummy_callback(session):
            session.run(None, make_dummy_input(model))

        sim.compute_encodings(dummy_callback)

        nodes_before_export = copy.deepcopy(sim.model.model.graph.node)
        output_before_export = sim.session.run(None, dummy_input)[0]

        sim.export(tmp_dir, "quant_sim_model", export_model=export_model)

        # model.graph should not be changed
        for node in nodes_before_export:
            assert node in sim.model.model.graph.node

        # Output should not change after export
        sim._rebuild_session()
        output_after_export = sim.session.run(None, dummy_input)[0]
        assert np.allclose(output_before_export, output_after_export)
        assert (
            os.path.exists(os.path.join(tmp_dir, "quant_sim_model.onnx"))
            == export_model
        )

        with open(
            os.path.join(tmp_dir, "quant_sim_model.encodings"), "rb"
        ) as json_file:
            encoding_data = json.load(json_file)

        assert encoding_data["producer"] == {
            "package": "aimet-onnx",
            "version": aimet_onnx.__version__,
        }

        activation_names = {
            encoding["name"] for encoding in encoding_data["activation_encodings"]
        }
        param_names = {
            encoding["name"] for encoding in encoding_data["param_encodings"]
        }
        assert activation_names == {"3", "4", "5", "input", "output"}
        assert param_names == {"conv_b", "conv_w", "fc_b", "fc_w"}

        if export_model:
            model_path = os.path.join(tmp_dir, "quant_sim_model.onnx")
            onnx.checker.check_model(model_path)
            model = onnx.load(model_path)
            assert not _has_aimet_supergroups(model)
            # Exported graph should not have any QcQuantizeOps
            assert not any(node.op_type == "QcQuantizeOp" for node in model.graph.node)
            # Exported graph should not have updated output names
            assert not any(
                output.name.endswith("updated") for output in model.graph.output
            )

    def test_export_model_1_0_0(self, tmp_dir):
        """Test to export encodings and model in 1.0.0 format"""
        model = build_dummy_model()
        sim = QuantizationSimModel(model, config_file=get_path_for_per_channel_config())

        sim.compute_encodings([make_dummy_input(model)])
        sim.export(tmp_dir, "quant_sim_model", encoding_version="1.0.0")

        with open(
            os.path.join(tmp_dir, "quant_sim_model.encodings"), "rb"
        ) as json_file:
            encoding_data = json.load(json_file)

        assert encoding_data["version"] == "1.0.0"
        assert encoding_data["producer"] == {
            "package": "aimet-onnx",
            "version": aimet_onnx.__version__,
        }
        assert isinstance(encoding_data["activation_encodings"], list)
        assert isinstance(encoding_data["param_encodings"], list)

        activation_keys = {enc["name"] for enc in encoding_data["activation_encodings"]}
        param_keys = {enc["name"] for enc in encoding_data["param_encodings"]}
        assert activation_keys == {"4", "input", "output"}
        assert param_keys == {"conv_w", "fc_w"}

        for enc in itertools.chain(
            encoding_data["param_encodings"], encoding_data["activation_encodings"]
        ):
            assert isinstance(enc, dict)
            assert enc.keys() == {
                "name",
                "enc_type",
                "dtype",
                "bw",
                "is_sym",
                "scale",
                "offset",
            }
            assert isinstance(enc["scale"], list)
            assert enc["dtype"] == "INT"
            if enc["name"] in param_keys:
                assert enc["enc_type"] == EncodingType.PER_CHANNEL.name
            else:
                assert enc["enc_type"] == EncodingType.PER_TENSOR.name

    @pytest.mark.parametrize("activation_type", [aimet_onnx.int8, aimet_onnx.float16])
    def test_export_model_2_0_0(self, tmp_path: pathlib.Path, activation_type):
        """Test to export encodings and model in 1.0.0 format"""
        model = build_dummy_model()
        sim = QuantizationSimModel(
            model,
            param_type=aimet_onnx.int8,
            activation_type=activation_type,
            config_file=get_path_for_per_channel_config(),
        )

        sim.compute_encodings([make_dummy_input(model)])

        sim.export(tmp_path, "quant_sim_model", encoding_version="2.0.0")

        with open(tmp_path / "quant_sim_model.encodings") as json_file:
            encodings = json.load(json_file)

        """
        When: Export encoding with 2.0.0 format
        Then: All enabled quantizers should be exported
        """
        assert encodings["version"] == "2.0.0"
        assert encodings["producer"] == {
            "package": "aimet-onnx",
            "version": aimet_onnx.__version__,
        }
        encodings = encodings["encodings"]
        encoding_keys = set(e["name"] for e in encodings)

        if activation_type == aimet_onnx.int8:
            assert encoding_keys == {
                "4",
                "5",
                "6",
                "conv_b",
                "conv_w",
                "fc_b",
                "fc_w",
                "input",
                "output",
            }
        else:
            assert encoding_keys == {
                "conv_w",
                "fc_w",
            }

        # Exported encoding can contain more entry than qc_quantize_op_dict since
        # some grid-preserving op's input/output encodings are auto-generated
        assert set(e["name"] for e in encodings) >= {
            name
            for name, qtzr in sim.qc_quantize_op_dict.items()
            if qtzr.enabled and qtzr.data_type == QuantizationDataType.int
        }

        # Cross-check with onnx QDQ.
        expected_encodings = _remove_onnx_qdq_nodes(sim.to_onnx_qdq())
        expected_encoding_keys = set(e["name"] for e in expected_encodings)

        if activation_type == aimet_onnx.int8:
            assert encoding_keys == expected_encoding_keys | {"conv_b", "fc_b"}
            encodings = [e for e in encodings if e["name"] in expected_encoding_keys]
        else:
            assert encoding_keys == expected_encoding_keys

        encodings = sorted(encodings, key=lambda e: e["name"])
        expected_encodings = sorted(expected_encodings, key=lambda e: e["name"])

        for e1, e2 in zip(encodings, expected_encodings):
            assert e1["name"] == e2["name"]
            assert e1["output_dtype"] == e2["output_dtype"]
            assert np.all(
                np.array(e1["y_scale"], dtype=np.float32)
                == np.array(e2["y_scale"], dtype=np.float32)
            )
            assert np.all(
                np.array(e1.get("y_zero_point", 0), dtype=np.int64)
                == np.array(e2.get("y_zero_point", 0), dtype=np.int64)
            )
            assert e1.get("axis") == e2.get("axis")
            assert e1.get("block_size") == e2.get("block_size")

    def test_lstm_no_optional_outputs(self):
        """
        LSTM without optional input/outputs
        """
        np.random.seed(0)
        lstm = onnx.helper.make_model(
            ir_version=10,
            opset_imports=[onnx.helper.make_opsetid("", 13)],
            graph=onnx.helper.make_graph(
                nodes=[
                    onnx.helper.make_node(
                        "LSTM",
                        inputs=["input", "W", "R", "B"],
                        outputs=["output"],
                        hidden_size=4,
                        name="lstm_node",
                    )
                ],
                name="lstm_model",
                inputs=[
                    onnx.helper.make_tensor_value_info(
                        "input", onnx.TensorProto.FLOAT, [1, 1, 3]
                    ),
                    onnx.helper.make_tensor_value_info(
                        "W", onnx.TensorProto.FLOAT, [1, 16, 3]
                    ),
                    onnx.helper.make_tensor_value_info(
                        "R", onnx.TensorProto.FLOAT, [1, 16, 4]
                    ),
                    onnx.helper.make_tensor_value_info(
                        "B", onnx.TensorProto.FLOAT, [1, 32]
                    ),
                ],
                outputs=[
                    onnx.helper.make_tensor_value_info(
                        "output", onnx.TensorProto.FLOAT, [1, 1, 4]
                    )
                ],
            ),
        )
        self._test_lstm(lstm)

    @torch.no_grad()
    @pytest.mark.parametrize("cls", [torch.nn.LSTM, torch.nn.GRU, torch.nn.RNN])
    @pytest.mark.parametrize("num_layers", [1, 2])
    @pytest.mark.parametrize("bidirectional", [False, True])
    def test_lstm(
        self, tmp_path: pathlib.Path, cls, num_layers: int, bidirectional: bool
    ):
        ort.set_seed(1)
        np.random.seed(1)
        torch.random.manual_seed(1)
        seq_len = 3
        batch_size = 5
        input_size = 100
        hidden_size = 200

        rnn = cls(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            bidirectional=bidirectional,
        )

        input = torch.randn(seq_len, batch_size, input_size)
        h0 = torch.randn(
            num_layers * (2 if bidirectional else 1), batch_size, hidden_size
        )
        c0 = torch.randn(
            num_layers * (2 if bidirectional else 1), batch_size, hidden_size
        )
        if cls == torch.nn.LSTM:
            inputs = (input, (h0, c0))
            input_names = ["input", "h0", "c0"]
            output_names = ["output", "hn", "cn"]
        else:
            inputs = (input, h0)
            input_names = ["input", "h0"]
            output_names = ["output", "hn"]

        torch.onnx.export(
            rnn,
            inputs,
            tmp_path / "rnn.onnx",
            input_names=input_names,
            output_names=output_names,
            dynamo=False,
        )
        model = onnx.load(tmp_path / "rnn.onnx")
        self._test_lstm(model)

    def test_lstm_single_output(self):
        """
        LSTM with single output (no hidden/cell state outputs)
        """
        lstm = onnx.helper.make_model(
            opset_imports=[onnx.helper.make_opsetid("", 13)],
            ir_version=10,
            graph=onnx.helper.make_graph(
                name="lstm_int32_cell",
                inputs=[
                    onnx.helper.make_tensor_value_info(
                        "input", onnx.TensorProto.FLOAT, [1, 1, 4]
                    ),
                ],
                outputs=[
                    onnx.helper.make_tensor_value_info(
                        "output", onnx.TensorProto.FLOAT, [1, 1, 8]
                    ),
                ],
                nodes=[
                    onnx.helper.make_node(
                        "LSTM",
                        inputs=["input", "W", "R", "B", "", "h0", "c0"],
                        outputs=["output"],
                        hidden_size=8,
                    ),
                ],
                initializer=[
                    onnx.helper.make_tensor(
                        name="W",
                        data_type=onnx.TensorProto.FLOAT,
                        dims=[1, 32, 4],
                        vals=[0.1] * (1 * 32 * 4),
                    ),
                    onnx.helper.make_tensor(
                        name="R",
                        data_type=onnx.TensorProto.FLOAT,
                        dims=[1, 32, 8],
                        vals=[0.1] * (1 * 32 * 8),
                    ),
                    onnx.helper.make_tensor(
                        name="B",
                        data_type=onnx.TensorProto.FLOAT,
                        dims=[1, 64],
                        vals=[0.0] * (1 * 64),
                    ),
                    onnx.helper.make_tensor(
                        name="h0",
                        data_type=onnx.TensorProto.FLOAT,
                        dims=[1, 1, 8],
                        vals=[0.0] * (1 * 1 * 8),
                    ),
                    onnx.helper.make_tensor(
                        name="c0",
                        data_type=onnx.TensorProto.FLOAT,
                        dims=[1, 1, 8],
                        vals=[0.0] * (1 * 1 * 8),
                    ),
                ],
            ),
        )
        self._test_lstm(lstm)

    def _test_lstm(self, model: onnx.ModelProto):
        op_type = next(
            node.op_type
            for node in model.graph.node
            if node.op_type in ("RNN", "GRU", "LSTM")
        )
        hidden_state_names = []
        cell_state_names = []
        for node in model.graph.node:
            if node.op_type in ("RNN", "GRU", "LSTM"):
                if len(node.input) > 5:
                    hidden_state_names.append("h0")
                hidden_state_names.append(node.output[0])
                if len(node.output) > 1:
                    hidden_state_names.append(node.output[1])
            if node.op_type == "LSTM":
                if len(node.input) > 6:
                    cell_state_names.append("c0")
                if len(node.output) > 2:
                    cell_state_names.append(node.output[2])

        with _apply_constraints(True):
            sim = aimet_onnx.QuantizationSimModel(model, config_file="enpu_v6")

        assert set(cell_state_names) == set(
            name
            for name, _ in sim._lstm_cell_state_quantizers(
                onnx_ir.from_proto(sim.model.model).graph
            )
        )

        """
        When: Created QuantizationSimModel with _apply_constraints(True)
        Then: All hidden states and cell states must share the same quantizer respectively
        """
        hidden_state_quantizers = set(
            sim.qc_quantize_op_dict[name] for name in hidden_state_names
        )
        hidden_state_quantizers = {q for q in hidden_state_quantizers if q.enabled}
        assert len(hidden_state_quantizers) == 1

        cell_state_quantizers = set()
        if op_type == "LSTM":
            cell_state_quantizers = set(
                sim.qc_quantize_op_dict[name] for name in cell_state_names
            )
            cell_state_quantizers = {q for q in cell_state_quantizers if q.enabled}
            assert len(cell_state_quantizers) == (1 if cell_state_names else 0)

        """
        When: Call _disable_lstm_cell_state_quantizers
        Then: LSTM cell quantizers should be disabled
        """
        sim._disable_lstm_cell_state_quantizers()
        if op_type == "LSTM":
            cell_state_quantizers = set(
                sim.qc_quantize_op_dict[name] for name in cell_state_names
            )
            cell_state_quantizers = {q for q in cell_state_quantizers if q.enabled}
            assert not cell_state_quantizers

        inputs = [make_dummy_input(model)]
        sim.compute_encodings(inputs)

        """
        When: Export to onnx QDQ
        Then: Exported QDQ model should produce close-enough output with sim
        """
        qdq_model = sim.to_onnx_qdq()
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        )
        sess = ort.InferenceSession(
            qdq_model.SerializeToString(),
            providers=["CPUExecutionProvider"],
            sess_options=sess_options,
        )
        output, *hncn = sess.run(None, inputs[0])
        output_, *hncn_ = sim.session.run(None, inputs[0])

        output_scale = onnx.numpy_helper.to_array(
            next(
                tensor
                for tensor in qdq_model.graph.initializer
                if tensor.name == "output_scale"
            )
        )
        assert np.allclose(output, output_, atol=output_scale)

        if hncn:
            hn_scale = onnx.numpy_helper.to_array(
                next(
                    tensor
                    for tensor in qdq_model.graph.initializer
                    if tensor.name == "hn_scale"
                )
            )
            hn, *_ = hncn
            hn_, *_ = hncn_
            assert np.allclose(hn, hn_, atol=hn_scale)

        if len(hncn) > 1:
            _, cn = hncn
            _, cn_ = hncn_
            assert np.allclose(cn, cn_, rtol=1e-3)
        else:
            cn = cn_ = None

        """
        When: Call _concretize_int32_lstm_cell_state_quantizers
        Then: int32 LSTM cell quantizers should be instantiated with fixed scale 2**-20
        """
        sim._concretize_int32_lstm_cell_state_quantizers()

        for cell_state_name in cell_state_names:
            qtzr = sim.qc_quantize_op_dict[cell_state_name]
            assert qtzr.enabled, cell_state_name
            assert qtzr.encodings[0].delta == 2**-20

        if cn is not None:
            assert sim.qc_quantize_op_dict["cn"].enabled

    @pytest.mark.parametrize("fuse_supergroups", (True, False))
    def test_single_residual(self, fuse_supergroups):
        model = single_residual_model().model
        if fuse_supergroups:
            model = _fuse_all_supergroups(model)
        with tempfile.TemporaryDirectory() as tempdir:
            sim = QuantizationSimModel(model, providers=["CPUExecutionProvider"])
            for quantizer in sim.qc_quantize_op_dict:
                sim.qc_quantize_op_dict[quantizer].enabled = True

            sim.compute_encodings(inputs=[make_dummy_input(model)])
            sim.export(tempdir, "quant_sim_model")

            with open(
                os.path.join(tempdir, "quant_sim_model.encodings"), "rb"
            ) as json_file:
                encoding_data = json.load(json_file)

            assert len(encoding_data["activation_encodings"]) + len(
                encoding_data["param_encodings"]
            ) == len(sim.qc_quantize_op_dict.keys())

            # Check that exported model is the same as original model
            model = single_residual_model().model
            exported_model = onnx.load(os.path.join(tempdir, "quant_sim_model.onnx"))
            assert not _has_aimet_supergroups(exported_model)

            for idx, t in enumerate(model.graph.input):
                assert t.name == exported_model.graph.input[idx].name

            for idx, t in enumerate(model.graph.output):
                assert t.name == exported_model.graph.output[idx].name

            model_cg = ConnectedGraph(onnx_ir.from_proto(model))
            exported_cg = ConnectedGraph(onnx_ir.from_proto(exported_model))
            for name, op in model_cg.get_all_ops().items():
                for idx, tensor in enumerate(op.inputs):
                    assert (
                        tensor.name == exported_cg.get_all_ops()[name].inputs[idx].name
                    )

                for idx, tensor in enumerate(op.outputs):
                    assert (
                        tensor.name == exported_cg.get_all_ops()[name].outputs[idx].name
                    )

    def test_insert_quantizer(self):
        model = single_residual_model().model
        reshape_output = next(
            iter(op.output[0] for op in model.graph.node if op.op_type == "Reshape")
        )
        sim = QuantizationSimModel(model, providers=["CPUExecutionProvider"])
        sim._insert_quantizer(reshape_output, is_param=False)
        sim.activation_names.append(reshape_output)
        sim._rebuild_session()
        sim.compute_encodings([make_dummy_input(model)])
        assert sim.qc_quantize_op_dict[reshape_output].get_encodings() is not None

    @pytest.mark.parametrize(
        "act_enc, param_enc",
        [
            (
                {
                    "bw": 8,
                    "dtype": "INT",
                    "enc_type": "PER_TENSOR",
                    "is_sym": False,
                    "offset": [0.0],
                    "scale": [0.023529411764705882],
                },
                {
                    "bw": 8,
                    "dtype": "INT",
                    "enc_type": "PER_TENSOR",
                    "is_sym": False,
                    "offset": [0.0],
                    "scale": [0.023529411764705882],
                },
            ),
            (
                {
                    "bw": 8,
                    "dtype": "INT",
                    "enc_type": "PER_TENSOR",
                    "is_sym": False,
                    "offset": [0.0],
                    "scale": [0.023529411764705882],
                },
                {
                    "bw": 8,
                    "dtype": "INT",
                    "enc_type": "PER_CHANNEL",
                    "is_sym": True,
                    "offset": [-128.0] * 10,
                    "scale": [0.023529411764705882] * 10,
                },
            ),
            (
                {
                    "bw": 16,
                    "dtype": "INT",
                    "enc_type": "PER_TENSOR",
                    "is_sym": False,
                    "offset": [0.0],
                    "scale": [1e-6],
                },
                {
                    "bw": 8,
                    "dtype": "INT",
                    "enc_type": "PER_CHANNEL",
                    "is_sym": True,
                    "offset": [-128.0] * 10,
                    "scale": [1e-6] * 10,
                },
            ),
        ],
    )
    @pytest.mark.parametrize("allow_overwrite", [True, False])
    @pytest.mark.parametrize("sim_type", [aimet_onnx.int8, aimet_onnx.float16])
    def test_load_encodings_to_sim_with_allow_overwrite(
        self, allow_overwrite, act_enc, param_enc, sim_type: qtype
    ):
        model = test_models.model_with_split().model

        sim = QuantizationSimModel(
            model,
            providers=CPU_PROVIDERS,
            param_type=sim_type,
            activation_type=sim_type,
        )

        encodings = {
            "param_encodings": [
                {"name": "conv1.weight", **param_enc},
            ],
            "activation_encodings": [
                {"name": "input", **act_enc},
                {"name": "/conv1/Conv_output_0", **act_enc},
            ],
            "version": "1.0.0",
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            enc_path = os.path.join(temp_dir, "model.encodings")
            with open(enc_path, "w") as f:
                json.dump(encodings, f, indent=4)

            load_encodings_to_sim(
                sim, enc_path, strict=False, allow_overwrite=allow_overwrite
            )

            sim.compute_encodings([make_dummy_input(model)])

            # If allow_overwrite is True, compute_encodings call will re-write the encodings.
            # If allow_overwrite is False, loaded encodings will be frozen
            for encoding in itertools.chain(
                encodings["activation_encodings"], encodings["param_encodings"]
            ):
                sim_enc = sim.qc_quantize_op_dict[encoding["name"]].export_encodings(
                    "1.0.0"
                )
                enc = (
                    act_enc
                    if encoding in encodings["activation_encodings"]
                    else param_enc
                )
                assert enc.keys() == sim_enc.keys()

                if allow_overwrite:
                    assert not np.allclose(sim_enc["scale"], enc["scale"])
                else:
                    assert np.allclose(sim_enc["scale"], enc["scale"])

                for key in enc:
                    if key not in ("scale", "offset"):
                        assert sim_enc[key] == enc[key]

    @pytest.mark.parametrize("encoding_version", ["0.6.1", "1.0.0", "2.0.0", "2.1.0"])
    def test_load_partial_encodings_to_sim(self, tmp_dir, encoding_version: str):
        model = single_residual_model().model
        sim = QuantizationSimModel(copy.deepcopy(model))
        for name in sim.activation_names:
            sim.qc_quantize_op_dict[name].enabled = False

        sim.compute_encodings([make_dummy_input(model)])
        sim.export(tmp_dir, "model", encoding_version=encoding_version)

        sim = QuantizationSimModel(copy.deepcopy(model))
        enabled_quantizers = {
            name for name, q in sim.qc_quantize_op_dict.items() if q.enabled
        }
        load_encodings_to_sim(
            sim,
            os.path.join(tmp_dir, "model.encodings"),
            strict=False,
            disable_missing_quantizers=False,
        )
        # No quantizers should be disabled by this
        enabled_quantizers_after_load = {
            name for name, q in sim.qc_quantize_op_dict.items() if q.enabled
        }
        assert enabled_quantizers_after_load == enabled_quantizers
        # None of the activation quantizers should be initialized
        assert not any(
            sim.qc_quantize_op_dict[name].is_initialized()
            for name in sim.activation_names
        )
        # All of the enabled param quantizers should be initialized
        assert all(
            sim.qc_quantize_op_dict[name].is_initialized()
            for name in sim.param_names
            if sim.qc_quantize_op_dict[name].enabled
        )

    @pytest.mark.parametrize(
        "param_type, act_type",
        [(aimet_onnx.int8, aimet_onnx.int16), (aimet_onnx.int8, aimet_onnx.int8)],
    )
    def test_fixed_range_for_model_inputs(self, param_type, act_type, tmp_dir):
        def onnx_callback(session, inputs):
            in_tensor = {"input": inputs}
            session.run(None, in_tensor)

        np.random.seed(0)
        torch.manual_seed(0)

        inputs = np.random.rand(128, 3, 32, 32).astype(np.float32)
        model = DummyModel()
        model.eval()

        torch.onnx.export(
            model,
            torch.as_tensor(inputs),
            os.path.join(tmp_dir, "dummy_model.onnx"),
            training=torch.onnx.TrainingMode.PRESERVE,
            input_names=["input"],
            output_names=["output"],
            dynamo=False,
        )

        onnx_model_cpu = load_model(os.path.join(tmp_dir, "dummy_model.onnx"))

        onnx_sim_cpu = QuantizationSimModel(
            onnx_model_cpu,
            param_type=param_type,
            activation_type=act_type,
            quant_scheme=QuantScheme.post_training_tf_enhanced,
        )

        onnx_sim_cpu.qc_quantize_op_dict["input"].set_fixed_encoding_range((0, 255.0))
        onnx_sim_cpu.qc_quantize_op_dict["output"].set_fixed_encoding_range((0.0, 1.0))

        onnx_sim_cpu.compute_encodings(onnx_callback, inputs)

        assert onnx_sim_cpu.qc_quantize_op_dict["input"].encodings[0].min == 0.0
        assert onnx_sim_cpu.qc_quantize_op_dict["input"].encodings[0].max == 255.0

        assert onnx_sim_cpu.qc_quantize_op_dict["output"].encodings[0].min == 0.0
        assert onnx_sim_cpu.qc_quantize_op_dict["output"].encodings[0].max == 1.0

        out_cpu = onnx_sim_cpu.session.run(None, {"input": inputs})[0]

    @pytest.mark.cuda
    def test_compare_encodings_cpu_gpu(self):
        """Test to compare encodings with PT"""

        def onnx_callback(session, inputs):
            in_tensor = {"input": inputs}
            session.run(None, in_tensor)

        np.random.seed(0)
        torch.manual_seed(0)

        inputs = np.random.rand(128, 3, 32, 32).astype(np.float32)
        model = DummyModel()
        model.eval()

        with tempfile.TemporaryDirectory() as tempdir:
            torch.onnx.export(
                model,
                torch.as_tensor(inputs),
                os.path.join(tempdir, "dummy_model.onnx"),
                training=torch.onnx.TrainingMode.PRESERVE,
                input_names=["input"],
                output_names=["output"],
                dynamo=False,
            )

            onnx_model_cpu = load_model(os.path.join(tempdir, "dummy_model.onnx"))
            onnx_model_gpu = load_model(os.path.join(tempdir, "dummy_model.onnx"))

            onnx_sim_cpu = QuantizationSimModel(
                onnx_model_cpu,
                providers=CPU_PROVIDERS,
                quant_scheme=QuantScheme.post_training_tf_enhanced,
                path=tempdir,
            )
            onnx_sim_gpu = QuantizationSimModel(
                onnx_model_gpu,
                providers=CUDA_PROVIDERS,
                quant_scheme=QuantScheme.post_training_tf_enhanced,
                path=tempdir,
            )

            for node in onnx_sim_gpu.model.graph().node:
                if node.op_type == "QcQuantizeOp":
                    if "CUDAExecutionProvider" in ort.get_available_providers():
                        assert node.domain == "aimet.customop.cuda"
            for node in onnx_sim_cpu.model.graph().node:
                if node.op_type == "QcQuantizeOp":
                    assert node.domain == "aimet.customop.cpu"

            onnx_sim_cpu.compute_encodings(onnx_callback, inputs)
            onnx_sim_gpu.compute_encodings(onnx_callback, inputs)
            out_cpu = onnx_sim_cpu.session.run(None, {"input": inputs})[0]
            out_gpu = onnx_sim_gpu.session.run(None, {"input": inputs})[0]
            onnx_sim_cpu.export(tempdir, "onnx_sim_cpu")
            onnx_sim_gpu.export(tempdir, "onnx_sim_gpu")

            assert np.max(np.abs(out_cpu - out_gpu)) < 0.05
            print(np.max(np.abs(out_cpu - out_gpu)))

            with open(os.path.join(tempdir, "onnx_sim_cpu.encodings")) as f:
                cpu_encodings = json.load(f)
            with open(os.path.join(tempdir, "onnx_sim_gpu.encodings")) as f:
                gpu_encodings = json.load(f)

            for i, name in enumerate(cpu_encodings["activation_encodings"]):
                assert (
                    np.max(
                        np.abs(
                            cpu_encodings["activation_encodings"][i]["scale"][0]
                            - gpu_encodings["activation_encodings"][i]["scale"][0]
                        )
                    )
                    < 0.05
                )
                assert (
                    cpu_encodings["activation_encodings"][i]["offset"]
                    == gpu_encodings["activation_encodings"][i]["offset"]
                )

            for i, name in enumerate(cpu_encodings["param_encodings"]):
                # Comparing the scale for first channel only
                assert (
                    np.max(
                        np.abs(
                            cpu_encodings["param_encodings"][i]["scale"][0]
                            - gpu_encodings["param_encodings"][i]["scale"][0]
                        )
                    )
                    < 0.05
                )
                assert (
                    cpu_encodings["param_encodings"][i]["offset"]
                    == gpu_encodings["param_encodings"][i]["offset"]
                )

    @pytest.mark.cuda
    def test_compare_encodings_cpu_gpu_fp16(self):
        """Test to compare encodings with PT"""
        np.random.seed(0)
        torch.manual_seed(0)

        inputs = np.random.rand(128, 3, 32, 32).astype(np.float32)
        model = DummyModel()
        model.eval()
        with tempfile.TemporaryDirectory() as tempdir:
            torch.onnx.export(
                model,
                torch.as_tensor(inputs),
                os.path.join(tempdir, "dummy_model.onnx"),
                training=torch.onnx.TrainingMode.PRESERVE,
                input_names=["input"],
                output_names=["output"],
                dynamo=False,
            )

            onnx_model_cpu = load_model(os.path.join(tempdir, "dummy_model.onnx"))
            onnx_model_gpu = load_model(os.path.join(tempdir, "dummy_model.onnx"))

            onnx_sim_cpu = QuantizationSimModel(
                onnx_model_cpu,
                providers=CPU_PROVIDERS,
                quant_scheme=QuantScheme.post_training_tf_enhanced,
                param_type="float16",
                activation_type="float16",
                path=tempdir,
            )
            onnx_sim_gpu = QuantizationSimModel(
                onnx_model_gpu,
                providers=CUDA_PROVIDERS,
                quant_scheme=QuantScheme.post_training_tf_enhanced,
                param_type="float16",
                activation_type="float16",
                path=tempdir,
            )

            for node in onnx_sim_gpu.model.graph().node:
                if node.op_type == "QcQuantizeOp":
                    if "CUDAExecutionProvider" in ort.get_available_providers():
                        assert node.domain == "aimet.customop.cuda"
            for node in onnx_sim_cpu.model.graph().node:
                if node.op_type == "QcQuantizeOp":
                    assert node.domain == "aimet.customop.cpu"

            out_cpu = onnx_sim_cpu.session.run(None, {"input": inputs})[0]
            out_gpu = onnx_sim_gpu.session.run(None, {"input": inputs})[0]

            assert np.max(np.abs(out_cpu - out_gpu)) < 0.05

    def test_per_channel_quantization(self, tmp_dir):
        model = single_residual_model().model
        sim = QuantizationSimModel(
            model,
            providers=CPU_PROVIDERS,
            config_file=get_path_for_per_channel_config(),
        )

        def dummy_callback(session, args):
            in_tensor = {"input": np.random.rand(1, 3, 32, 32).astype(np.float32)}
            session.run(None, in_tensor)

        sim.qc_quantize_op_dict["fc.weight"].enable_per_channel_quantization()
        sim.compute_encodings(inputs=[make_dummy_input(model)])

        sim.export(tmp_dir, "encodings")
        with open(os.path.join(tmp_dir, "encodings.encodings")) as json_file:
            encoding_data = json.load(json_file)
            param_encodings = {
                encoding["name"]: encoding
                for encoding in encoding_data["param_encodings"]
            }

        for param_name in sim.param_names:
            qc_op = sim.qc_quantize_op_dict[param_name]
            if qc_op.quant_info.usePerChannelMode and qc_op.enabled:
                num_channels = qc_op.tensor_quantizer_params.tensor_shape[
                    qc_op.tensor_quantizer_params.channel_axis
                ]
                assert num_channels == len(qc_op.get_encodings())
                assert num_channels == len(param_encodings[param_name]["scale"])
                for encoding in qc_op.get_encodings():
                    assert encoding.bw == 8
                    assert encoding.min != encoding.max

    @pytest.mark.parametrize(
        "model_factory", (transposed_conv_model, depthwise_transposed_conv_model)
    )
    def test_per_channel_quant_conv_transpose(self, model_factory):
        model = model_factory()
        sim = QuantizationSimModel(
            model,
            providers=CPU_PROVIDERS,
            config_file=get_path_for_per_channel_config(),
        )

        def dummy_callback(session, args):
            in_tensor = {"input": np.random.rand(10, 10, 4, 4).astype(np.float32)}
            session.run(None, in_tensor)

        with aimet_onnx.compute_encodings(sim):
            dummy_callback(sim.session, None)

        for op in sim.connected_graph.ordered_ops:
            if not op.type == "ConvTranspose":
                continue
            param_name = op.inputs[1].name
            for weight in sim.model.graph().initializer:
                if weight.name == param_name:
                    break
            else:
                raise RuntimeError(f"Param {param_name} not found in model")
            groups = op.groups
            qc_op = sim.qc_quantize_op_dict[param_name]
            if groups not in (None, 1):
                assert not qc_op.quant_info.usePerChannelMode
                assert len(qc_op.get_encodings()) == 1
            else:
                assert qc_op.quant_info.usePerChannelMode
                assert len(qc_op.get_encodings()) == weight.dims[1]
                assert qc_op.quant_info.channelAxis == 1
            assert qc_op.quant_info.enabled

    @pytest.mark.parametrize("export_int32_bias", [False, True])
    @pytest.mark.parametrize(
        "config_file",
        [
            "default_config_per_channel.json",
            "default_config.json",
        ],
    )
    @pytest.mark.parametrize(
        "encoding_version",
        [
            "0.6.1",
            "1.0.0",
            "2.0.0",
        ],
    )
    @pytest.mark.parametrize(
        "param_type",
        [
            aimet_onnx.int8,
            aimet_onnx.float16,
        ],
    )
    @pytest.mark.parametrize(
        "activation_type",
        [
            aimet_onnx.int8,
            aimet_onnx.float16,
        ],
    )
    def test_load_encodings(
        self,
        tmp_dir,
        param_type,
        activation_type,
        encoding_version: str,
        config_file: str,
        export_int32_bias: bool,
    ):
        model = single_residual_model().model
        sim = QuantizationSimModel(
            copy.deepcopy(model),
            param_type=param_type,
            activation_type=activation_type,
            config_file=config_file,
        )

        dummy_tensor = {"input": np.random.rand(1, 3, 32, 32).astype(np.float32)}

        sim.compute_encodings((dummy_tensor,))
        sim.export(
            tmp_dir,
            "onnx_sim",
            encoding_version=encoding_version,
            export_int32_bias=export_int32_bias,
        )

        out2 = sim.session.run(None, dummy_tensor)

        sim2 = QuantizationSimModel(
            copy.deepcopy(model),
            param_type=param_type,
            activation_type=activation_type,
            config_file=config_file,
        )
        load_encodings_to_sim(
            sim2,
            os.path.join(tmp_dir, "onnx_sim.encodings"),
            allow_overwrite=False,
            strict=not export_int32_bias,
        )
        sim2.compute_encodings([{"input": dummy_tensor["input"] * 2 + 1}])
        out3 = sim2.session.run(None, dummy_tensor)

        assert np.allclose(out2, out3, atol=np.finfo(np.float16).eps * 3)

        assert sim.to_onnx_qdq(export_int32_bias=True) == sim2.to_onnx_qdq(
            export_int32_bias=True
        )
        assert sim.to_onnx_qdq(export_int32_bias=False) == sim2.to_onnx_qdq(
            export_int32_bias=False
        )

    @pytest.mark.parametrize("encoding_version", ["0.6.1", "1.0.0", "2.0.0", "2.1.0"])
    def test_load_encodings_assertion(self, tmp_dir, encoding_version: str):
        model = single_residual_model().model

        sim = QuantizationSimModel(model, config_file=get_path_for_per_channel_config())

        def callback(session, args):
            in_tensor = {"input": np.random.rand(1, 3, 32, 32).astype(np.float32)}
            session.run(None, in_tensor)

        with aimet_onnx.compute_encodings(sim):
            callback(sim.session, None)

        sim.export(tmp_dir, "onnx_sim", encoding_version=encoding_version)
        model = multi_output_model().model
        sim = QuantizationSimModel(model)
        with pytest.raises(AssertionError):
            load_encodings_to_sim(
                sim, os.path.join(tmp_dir, "onnx_sim.encodings"), strict=False
            )

    @pytest.mark.parametrize("encoding_version", ["0.6.1", "1.0.0", "2.0.0", "2.1.0"])
    def test_load_encodings_with_missing_quantizer(
        self, tmp_dir, encoding_version: str
    ):
        model = models_for_tests.conv_relu_model()
        sim = QuantizationSimModel(
            copy.deepcopy(model), providers=["CPUExecutionProvider"], path=tmp_dir
        )
        dummy_input = make_dummy_input(sim.model.model)

        sim.compute_encodings([make_dummy_input(model)])
        quantized_tensors = {
            name for name, q in sim.qc_quantize_op_dict.items() if q.enabled
        }
        output = sim.session.run(None, dummy_input)
        sim.export(tmp_dir, "onnx_sim", encoding_version=encoding_version)

        # Create a new quantsim model
        sim_2 = QuantizationSimModel(
            copy.deepcopy(model), providers=["CPUExecutionProvider"], path=tmp_dir
        )

        # Clear all quantizers from the sim
        QuantizationSimModel._remove_quantizers(sim_2._model)
        sim_2.qc_quantize_op_dict = {}

        # Loading encodings with strict=False should re-load all the quantizers
        with (
            pytest.raises(RuntimeError)
            if encoding_version
            in ("2.0.0", "2.1.0")  # 2.x does not support adding new quantizers
            else contextlib.nullcontext()
        ):
            load_encodings_to_sim(
                sim_2, os.path.join(tmp_dir, "onnx_sim.encodings"), strict=False
            )

        if encoding_version in ("2.0.0", "2.1.0"):
            return

        loaded_quantized_tensors = {
            name for name, q in sim_2.qc_quantize_op_dict.items() if q.enabled
        }
        assert loaded_quantized_tensors == quantized_tensors

        # Outputs should exactly match after loading
        output_after_load = sim_2.session.run(None, dummy_input)
        for tensor1, tensor2 in zip(output, output_after_load):
            assert np.all(tensor1 == tensor2)

    @pytest.mark.parametrize("strict", [False, True])
    @pytest.mark.parametrize("encoding_version", ["0.6.1", "1.0.0", "2.0.0", "2.1.0"])
    def test_load_encodings_strict_and_non_strict(
        self, strict: bool, encoding_version: str
    ):
        torch.random.manual_seed(0)
        np.random.seed(0)
        model = single_residual_model().model
        output_name = model.graph.output[0].name

        # Update weights for testing is_unsigned_symmetric override later
        weight_initializers = [
            i.name for i in model.graph.initializer if len(i.dims) > 1
        ]
        weight_initializer_3 = [
            i for i in model.graph.initializer if i.name == weight_initializers[3]
        ][0]
        weight_initializer_3_data = onnx.numpy_helper.to_array(weight_initializer_3)
        weight_initializer_3.raw_data = np.asarray(
            np.abs(weight_initializer_3_data), dtype=np.float32
        ).tobytes()

        with tempfile.TemporaryDirectory() as tempdir:
            sim = QuantizationSimModel(copy.deepcopy(model))

            conv_ops = [
                node for node in sim.model.model.graph.node if node.op_type == "Conv"
            ]
            relu_ops = [
                node for node in sim.model.model.graph.node if node.op_type == "Relu"
            ]
            avgpool_ops = [
                node
                for node in sim.model.model.graph.node
                if node.op_type == "AveragePool"
            ]

            act_1 = conv_ops[0].output[0]
            act_2 = relu_ops[0].output[0]
            act_3 = avgpool_ops[0].output[0]
            act_4 = conv_ops[2].output[0]
            sim.get_qc_quantize_op()[act_1].enabled = True
            sim.get_qc_quantize_op()[act_2].enabled = False
            sim.get_qc_quantize_op()[act_3].data_type = QuantizationDataType.float
            sim.get_qc_quantize_op()[act_3].bitwidth = 16
            sim.get_qc_quantize_op()[weight_initializers[0]].bitwidth = 16
            sim.get_qc_quantize_op()[act_4].bitwidth = 4
            sim.get_qc_quantize_op()[
                weight_initializers[1]
            ].use_symmetric_encodings = False
            sim.get_qc_quantize_op()[weight_initializers[2]].use_strict_symmetric = True
            sim.get_qc_quantize_op()[
                weight_initializers[3]
            ].use_unsigned_symmetric = True

            def callback(session, args):
                in_tensor = {"input": np.random.rand(1, 3, 32, 32).astype(np.float32)}
                session.run(None, in_tensor)

            dummy_tensor = {"input": np.random.rand(1, 3, 32, 32).astype(np.float32)}

            with aimet_onnx.compute_encodings(sim):
                callback(sim.session, None)
            sim.export(tempdir, "onnx_sim", encoding_version=encoding_version)
            out2 = sim.session.run(None, dummy_tensor)
            del sim

            sim = QuantizationSimModel(copy.deepcopy(model))
            if strict:
                with pytest.raises(AssertionError):
                    load_encodings_to_sim(
                        sim, os.path.join(tempdir, "onnx_sim.encodings"), strict=strict
                    )
            else:
                mismatched_encodings = load_encodings_to_sim(
                    sim, os.path.join(tempdir, "onnx_sim.encodings"), strict=strict
                )
                out3 = sim.session.run(None, dummy_tensor)
                sim.export(
                    tempdir, "loaded_onnx_sim", encoding_version=encoding_version
                )

                assert sim.get_qc_quantize_op()[act_1].enabled
                assert not sim.get_qc_quantize_op()[act_2].enabled

                if encoding_version in ("0.6.1", "1.0.0"):
                    # 2.0.0 encoding does not have float16 encodings
                    assert (
                        sim.get_qc_quantize_op()[act_3].data_type
                        == QuantizationDataType.float
                    )
                    assert sim.get_qc_quantize_op()[act_3].bitwidth == 16
                assert sim.get_qc_quantize_op()[weight_initializers[0]].bitwidth == 16
                assert sim.get_qc_quantize_op()[act_4].bitwidth == 4
                assert not sim.get_qc_quantize_op()[
                    weight_initializers[1]
                ].use_symmetric_encodings
                assert sim.get_qc_quantize_op()[
                    weight_initializers[2]
                ].use_strict_symmetric
                assert sim.get_qc_quantize_op()[
                    weight_initializers[3]
                ].use_unsigned_symmetric

                reconfigured_quantizers = {
                    sim.qc_quantize_op_dict[name]
                    for name in (act_1, act_2, act_3, act_4, *weight_initializers[:4])
                }
                reconfigured_tensors = [
                    name
                    for name, q in sim.qc_quantize_op_dict.items()
                    if q in reconfigured_quantizers
                ]

                # int32 bias encodings exported with 2.0.0 aren't mismatches
                assert len(mismatched_encodings) == len(reconfigured_tensors)

                assert np.allclose(
                    out2,
                    out3,
                    atol=sim.qc_quantize_op_dict[output_name].get_encodings()[0].delta,
                )  # Bit flip is possible from recomputing min/max during load

    @pytest.mark.parametrize("encoding_version", ["0.6.1", "1.0.0", "2.0.0", "2.1.0"])
    @pytest.mark.parametrize("target_sim_type", [aimet_onnx.int8, aimet_onnx.float16])
    def test_load_encodings_per_channel_matmul(
        self, tmp_dir, encoding_version: str, target_sim_type: qtype
    ):
        model = models_for_tests.weight_matmul_model()
        sim = QuantizationSimModel(
            copy.deepcopy(model),
            config_file="htp_v81",
        )
        dummy_input = make_dummy_input(model)
        sim.compute_encodings([dummy_input])
        out1 = sim.session.run(None, dummy_input)
        sim.export(tmp_dir, "export", encoding_version=encoding_version)
        sim_2 = QuantizationSimModel(
            copy.deepcopy(model),
            config_file="htp_v81",
            param_type=target_sim_type,
            activation_type=target_sim_type,
        )

        load_encodings_to_sim(
            sim_2,
            os.path.join(tmp_dir, "export.encodings"),
            strict=target_sim_type == aimet_onnx.int8,
        )
        out2 = sim_2.session.run(None, dummy_input)
        assert np.allclose(out1, out2)

    @pytest.mark.parametrize(
        "swap_quantizer_func, is_lpbq",
        [
            (
                partial(
                    set_lpbq_for_params,
                    op_types=("MatMul", "Conv", "Gemm"),
                    strict=False,
                ),
                True,
            ),
            (
                partial(
                    set_blockwise_quantization_for_weights,
                    op_types=("MatMul", "Conv", "Gemm"),
                    strict=False,
                    symmetric=True,
                ),
                False,
            ),
        ],
    )
    @pytest.mark.parametrize("encoding_version", ["1.0.0", "2.0.0", "2.1.0"])
    @pytest.mark.parametrize("strict", [True, False])
    def test_load_per_block_and_lpbq_encodings(
        self,
        swap_quantizer_func,
        is_lpbq: bool,
        encoding_version: str,
        strict: bool,
    ):
        torch.manual_seed(0)
        np.random.seed(0)
        model = single_residual_model()
        model_2 = copy.deepcopy(model)
        dummy_input = make_dummy_input(model.model)
        bq_layers = ("MatMul", "Conv", "Gemm")
        bq_weights = set()

        for node in model.graph().node:
            if node.op_type in bq_layers:
                bq_weights.add(node.input[1])

        # Input shape is not compatible with block size
        bq_weights.remove(model.graph().node[0].input[1])

        sim = QuantizationSimModel(model, param_type="int16", activation_type="int16")
        swap_quantizer_func(sim=sim, bitwidth=4, block_size=4)

        sim.compute_encodings([dummy_input])
        out1 = sim.session.run(None, dummy_input)
        with tempfile.TemporaryDirectory() as tempdir:
            sim.export(tempdir, "export", encoding_version=encoding_version)

            sim_2 = QuantizationSimModel(
                model_2, param_type="int16", activation_type="int16"
            )

            if strict:
                # In strict mode, non-BQ/LPBQ quantizers are not allowed to load BQ/LPBQ encodings.
                # load_encodings_to_sim will throw AssertionError in this case.
                with pytest.raises(AssertionError):
                    load_encodings_to_sim(
                        sim_2, os.path.join(tempdir, "export.encodings"), strict=strict
                    )
                return

            load_encodings_to_sim(
                sim_2, os.path.join(tempdir, "export.encodings"), strict=strict
            )
            out2 = sim_2.session.run(None, dummy_input)
            sim_2.export(tempdir, "export_2", encoding_version=encoding_version)
            with open(os.path.join(tempdir, "export.encodings"), "rb") as f1:
                encodings_1 = json.load(f1)
            with open(os.path.join(tempdir, "export_2.encodings"), "rb") as f2:
                encodings_2 = json.load(f2)
            assert encodings_1 == encodings_2

            if encoding_version == "1.0.0":
                assert encodings_1["param_encodings"]
                bq_enc_type = "LPBQ" if is_lpbq else "PER_BLOCK"
                assert any(
                    e["enc_type"] == bq_enc_type for e in encodings_1["param_encodings"]
                )
            else:
                assert encodings_1["encodings"]
                if is_lpbq:
                    assert any(_is_lpbq_2_x(e) for e in encodings_1["encodings"])
                else:
                    assert any(
                        "block_size" in e and not _is_lpbq_2_x(e)
                        for e in encodings_1["encodings"]
                    )

            assert np.allclose(out1, out2)

    @pytest.mark.parametrize(
        "swap_quantizer_func, is_lpbq",
        [
            (
                partial(
                    set_lpbq_for_params,
                    op_types=("ConvTranspose",),
                    strict=True,
                ),
                True,
            ),
            (
                partial(
                    set_blockwise_quantization_for_weights,
                    op_types=("ConvTranspose",),
                    strict=True,
                    symmetric=True,
                ),
                False,
            ),
        ],
    )
    @pytest.mark.parametrize("encoding_version", ["1.0.0", "2.0.0", "2.1.0"])
    def test_load_per_block_and_lpbq_conv_transpose(
        self, swap_quantizer_func, is_lpbq: bool, encoding_version: str
    ):
        torch.manual_seed(0)
        np.random.seed(0)
        model = models_for_tests.pointwise_convtranspose1d((1, 64, 32))
        model_2 = copy.deepcopy(model)
        sim = QuantizationSimModel(model)
        swap_quantizer_func(sim=sim, bitwidth=4, block_size=4)
        dummy_input = make_dummy_input(model)

        sim.compute_encodings([dummy_input])
        out1 = sim.session.run(None, dummy_input)
        with tempfile.TemporaryDirectory() as tempdir:
            sim.export(tempdir, "export", encoding_version=encoding_version)

            sim2 = QuantizationSimModel(model_2)
            swap_quantizer_func(sim=sim2, bitwidth=4, block_size=4)

            load_encodings_to_sim(
                sim2, os.path.join(tempdir, "export.encodings"), strict=True
            )
            out2 = sim2.session.run(None, dummy_input)

            sim2.export(tempdir, "export_2", encoding_version=encoding_version)
            with open(os.path.join(tempdir, "export.encodings"), "rb") as f1:
                encodings_1 = json.load(f1)
            with open(os.path.join(tempdir, "export_2.encodings"), "rb") as f2:
                encodings_2 = json.load(f2)
            assert encodings_1 == encodings_2
            if encoding_version == "1.0.0":
                assert encodings_1["param_encodings"]
                bq_enc_type = "LPBQ" if is_lpbq else "PER_BLOCK"
                assert any(
                    e["enc_type"] == bq_enc_type for e in encodings_1["param_encodings"]
                )
            else:
                assert encodings_1["encodings"]
                if is_lpbq:
                    assert any(_is_lpbq_2_x(e) for e in encodings_1["encodings"])
                else:
                    assert any(
                        "block_size" in e and not _is_lpbq_2_x(e)
                        for e in encodings_1["encodings"]
                    )
            assert np.allclose(out1, out2)

    @pytest.mark.parametrize("strict", [False, True])
    @pytest.mark.parametrize("encoding_version", ["1.0.0", "2.0.0", "2.1.0"])
    def test_mismatching_lpbq_settings(self, strict: bool, encoding_version: str):
        torch.manual_seed(0)
        np.random.seed(0)
        model = single_residual_model()
        model_2 = copy.deepcopy(model)
        dummy_input = make_dummy_input(model.model)

        sim = QuantizationSimModel(model, param_type="int16", activation_type="int16")
        set_lpbq_for_params(
            sim,
            op_types=("MatMul", "Conv", "Gemm"),
            bitwidth=4,
            block_size=4,
            strict=False,
        )

        sim.compute_encodings([dummy_input])
        out1 = sim.session.run(None, dummy_input)
        with tempfile.TemporaryDirectory() as tempdir:
            sim.export(tempdir, "export", encoding_version=encoding_version)

            sim_2 = QuantizationSimModel(
                model_2, param_type="int16", activation_type="int16"
            )
            set_lpbq_for_params(
                sim_2,
                op_types=("MatMul", "Conv", "Gemm"),
                bitwidth=2,
                block_size=2,
                strict=False,
            )

            sim_2.compute_encodings(
                lambda session, _: session.run(None, dummy_input), None
            )
            out2 = sim_2.session.run(None, dummy_input)
            assert not np.allclose(out1, out2)

            if strict:
                with pytest.raises(AssertionError):
                    load_encodings_to_sim(
                        sim_2, os.path.join(tempdir, "export.encodings"), strict=strict
                    )
            else:
                load_encodings_to_sim(
                    sim_2, os.path.join(tempdir, "export.encodings"), strict=strict
                )
                out2 = sim_2.session.run(None, dummy_input)
                sim_2.export(tempdir, "export_2", encoding_version=encoding_version)
                with open(os.path.join(tempdir, "export.encodings"), "rb") as f1:
                    encodings_1 = json.load(f1)
                with open(os.path.join(tempdir, "export_2.encodings"), "rb") as f2:
                    encodings_2 = json.load(f2)
                assert encodings_1 == encodings_2
                assert np.allclose(out1, out2)

    def test_model_with_constants(self):
        model = multi_input_with_constant_model()
        with tempfile.TemporaryDirectory() as tempdir:
            sim = QuantizationSimModel(model)
            assert sim.qc_quantize_op_dict["/add0/Constant_output_0"].enabled == True
            assert sim.qc_quantize_op_dict["/add2/Constant_output_0"].enabled == True

    def test_multiple_output_quantsim(self):
        model = multi_output_model()
        sample_input = np.random.rand(128, 3, 32, 32).astype(np.float32)
        sim = QuantizationSimModel(
            model=model,
            quant_scheme=QuantScheme.post_training_tf_enhanced,
            param_type="int8",
            activation_type="int8",
        )
        sim.session.run(None, {"input": sample_input})

    def test_quantsim_init_memory_usage(self):
        """
        When: Instantiate a quantsim model with high activation memory usage
        Then: Memory usage should not spike
        """
        num_layers = 2**9
        activation_dim = 2**13
        batch_size = 2**8
        total_act_memory = num_layers * activation_dim * batch_size

        # Create a model with very high total activation memory usage
        layers = [
            onnx.helper.make_node(
                "Constant",
                inputs=[],
                outputs=["shape"],
                name="shape",
                value=onnx.numpy_helper.from_array(
                    np.array([batch_size, activation_dim], dtype=np.dtype("int64"))
                ),
            ),
            onnx.helper.make_node(
                "Expand", inputs=["input", "shape"], outputs=["act0"], name="reshape"
            ),
        ]
        for idx in range(num_layers):
            layers.append(
                onnx.helper.make_node(
                    "Sigmoid",
                    inputs=[f"act{idx}"],
                    outputs=[f"act{idx + 1}"],
                    name=f"layer_{idx}",
                )
            )

        input_tensor = onnx.helper.make_tensor_value_info(
            "input", onnx.TensorProto.FLOAT, [1, 1]
        )
        output_tensor = onnx.helper.make_tensor_value_info(
            f"act{num_layers}", onnx.TensorProto.FLOAT, [batch_size, activation_dim]
        )
        graph = onnx.helper.make_graph(
            layers,
            "graph",
            initializer=[],
            inputs=[input_tensor],
            outputs=[output_tensor],
        )
        model = make_model(graph)

        with tempfile.TemporaryDirectory() as tempdir:
            tracemalloc.start()
            sim = QuantizationSimModel(model)
            current_mem, peak_mem = tracemalloc.get_traced_memory()
            tracemalloc.stop()

        assert peak_mem < current_mem + 0.25 * total_act_memory
        assert peak_mem < current_mem * 5

    @pytest.mark.skip_on_windows_arm64(
        "onnxruntime_extensions is not available on Windows ARM64"
    )
    def test_model_with_custom_ops(self, tmp_dir):
        from onnxruntime_extensions import get_library_path

        def dummy_callback(session, args):
            calib_data = {"input": np.random.rand(1, 3, 64, 64).astype(np.float32)}
            _ = session.run(None, calib_data)

        model = custom_add_model()
        sim = QuantizationSimModel(
            model=model,
            quant_scheme=QuantScheme.post_training_tf_enhanced,
            param_type="int8",
            activation_type="int8",
            user_onnx_libs=[get_library_path()],
            path=tmp_dir,
        )
        sim.save_model_graph("./quantized_custom_model")
        with aimet_onnx.compute_encodings(sim):
            dummy_callback(sim.session, None)

        sim.export(tmp_dir, "custom_op_model")

    @pytest.mark.parametrize(
        "model",
        [
            models_for_tests.weight_matmul_model(10, 20),
            models_for_tests.weight_gemm_model(10, 20, False),
            models_for_tests.weight_gemm_model(10, 20, True),
        ],
    )
    def test_matmul_quantization_axis(self, model):
        quantsim_config = {
            "defaults": {
                "ops": {"is_output_quantized": "True", "is_symmetric": "False"},
                "params": {"is_quantized": "False", "is_symmetric": "True"},
                "strict_symmetric": "False",
                "per_channel_quantization": "True",
            },
            "params": {"weight": {"is_quantized": "True"}},
            "op_type": {},
            "supergroups": [],
            "model_input": {},
            "model_output": {},
        }
        output_features = model.graph.output[0].type.tensor_type.shape.dim[-1].dim_value
        with tempfile.TemporaryDirectory() as temp_dir:
            config_file = os.path.join(temp_dir, "config.json")
            with open(config_file, "w") as f:
                json.dump(quantsim_config, f)
            sim = QuantizationSimModel(
                model=model, config_file=config_file, path=temp_dir
            )

            sim.compute_encodings([make_dummy_input(model)])
            assert len(sim.qc_quantize_op_dict["weight"].encodings) == output_features

    @pytest.mark.parametrize(
        "model_factory", [linear_split_into_matmul_add, unfusable_matmul_add]
    )
    def test_linear_split_into_matmul_add_supergroup(self, model_factory):
        model = model_factory()
        with tempfile.TemporaryDirectory() as tempdir:
            quantsim_config = {
                "defaults": {
                    "ops": {"is_output_quantized": "True", "is_symmetric": "False"},
                    "params": {"is_quantized": "False", "is_symmetric": "True"},
                    "strict_symmetric": "False",
                    "per_channel_quantization": "True",
                },
                "params": {"weight": {"is_quantized": "True"}},
                "op_type": {},
                "supergroup_pass_list": ["MatmulAdd"],
                "supergroups": [],
                "model_input": {"is_input_quantized": "True"},
                "model_output": {},
            }
            config_file = os.path.join(tempdir, "config.json")
            with open(config_file, "w") as f:
                json.dump(quantsim_config, f)

            sim = QuantizationSimModel(
                model, activation_type="int16", config_file=config_file
            )

            sim.compute_encodings(make_dummy_input(model.model) for _ in range(3))
            sim.export(tempdir, "linear_matmul_add_pattern")
            with open(
                os.path.join(tempdir, "linear_matmul_add_pattern.encodings")
            ) as json_file:
                encoding_data = json.load(json_file)

        # Ensure that the encodings for the second input of Add op (bias) and output of MatMul aren't in JSON file.
        if model_factory == linear_split_into_matmul_add:
            assert len(encoding_data["activation_encodings"]) == 2
            assert len(encoding_data["param_encodings"]) == 1
            activation_names = {
                encoding["name"] for encoding in encoding_data["activation_encodings"]
            }
            assert activation_names == {"input", "output"}
        else:
            assert len(encoding_data["activation_encodings"]) == 4
            assert len(encoding_data["param_encodings"]) == 1
            activation_names = {
                encoding["name"] for encoding in encoding_data["activation_encodings"]
            }
            assert activation_names == {
                "input",
                "not_a_bias",
                "/MatMul_output_0",
                "output",
            }

    def test_linear_split_into_matmul_add(self):
        model = linear_split_into_matmul_add()
        with tempfile.TemporaryDirectory() as tempdir:
            quantsim_config = {
                "defaults": {
                    "ops": {"is_output_quantized": "True", "is_symmetric": "False"},
                    "params": {"is_quantized": "False", "is_symmetric": "True"},
                    "strict_symmetric": "False",
                    "per_channel_quantization": "True",
                },
                "params": {"weight": {"is_quantized": "True"}},
                "op_type": {},
                "supergroup_pass_list": [],
                "supergroups": [],
                "model_input": {"is_input_quantized": "True"},
                "model_output": {},
            }
            config_file = os.path.join(tempdir, "config.json")
            with open(config_file, "w") as f:
                json.dump(quantsim_config, f)

            sim = QuantizationSimModel(
                model, activation_type="int16", config_file=config_file
            )

            sim.compute_encodings(make_dummy_input(model.model) for _ in range(3))
            sim.export(tempdir, "linear_matmul_add_pattern")
            with open(
                os.path.join(tempdir, "linear_matmul_add_pattern.encodings")
            ) as json_file:
                encoding_data = json.load(json_file)

        # Ensure that the encodings for the second input of Add op (bias) and output of MatMul are in JSON file.
        assert len(encoding_data["activation_encodings"]) == 4
        assert len(encoding_data["param_encodings"]) == 1
        activation_names = {
            encoding["name"] for encoding in encoding_data["activation_encodings"]
        }
        assert activation_names == {
            "input",
            "linear.bias",
            "/linear/MatMul_output_0",
            "output",
        }

    @pytest.mark.skip(
        "OOM issues from high CPU memory usage, optimize quantsim memory usage before enabling"
    )
    def test_large_model(self):
        """
        When: Model is > 2GB
        Then: 1) We can still run the model
              2) We can still export the model
              3) Exported model contains all weights
        """
        # First create a model with is >= 2GB
        # Model size: (2 ** 5 layers) * (2 ** 15 * 2 ** 15 weights/layer) * (4 bytes/weight) = 2 ** 31 bytes
        num_layers = 2**5
        weight_shape = [2**12, 2**12]
        weights = []
        layers = []
        for idx in range(num_layers):
            layers.append(
                onnx.helper.make_node(
                    "MatMul",
                    inputs=[f"act{idx}", f"weight_{idx}"],
                    outputs=[f"act{idx + 1}_relu"],
                    name=f"matmul_{idx}",
                )
            )
            layers.append(
                onnx.helper.make_node(
                    "Relu",
                    inputs=[f"act{idx + 1}_relu"],
                    outputs=[f"act{idx + 1}"],
                    name=f"relu_{idx}",
                )
            )
            data = np.empty(weight_shape, dtype=np.float32)
            data[0][0] = idx  # Prevents simplifier from combining weights
            weights.append(onnx.numpy_helper.from_array(data, name=f"weight_{idx}"))

        input_tensor = onnx.helper.make_tensor_value_info(
            "act0", onnx.TensorProto.FLOAT, [1, weight_shape[0]]
        )
        output_tensor = onnx.helper.make_tensor_value_info(
            f"act{num_layers}", onnx.TensorProto.FLOAT, [1, weight_shape[1]]
        )
        graph = onnx.helper.make_graph(
            layers,
            "large_graph",
            initializer=weights,
            inputs=[input_tensor],
            outputs=[output_tensor],
        )
        model = make_model(graph)

        assert model.ByteSize() > onnx.checker.MAXIMUM_PROTOBUF
        with tempfile.TemporaryDirectory() as tempdir:
            sim = QuantizationSimModel(model)
            sim.export(tempdir, "large_model")
            loaded_model = onnx.load(os.path.join(tempdir, "large_model.onnx"))
            # Check that all weights are contained in the loaded model
            assert len(loaded_model.graph.initializer) == len(model.graph.initializer)
            assert loaded_model.ByteSize() > onnx.checker.MAXIMUM_PROTOBUF
            assert sim.model.model.ByteSize() > onnx.checker.MAXIMUM_PROTOBUF

        # Check that the model data is unchanged
        for idx in range(num_layers):
            assert (
                onnx.numpy_helper.to_array(sim.model.graph().initializer[idx])[0][0]
                == idx
            )

    def test_op_params_to_ignore(self):
        model = models_for_tests.resize_op_model()
        with tempfile.TemporaryDirectory() as tempdir:
            sim = QuantizationSimModel(model)
            # params of specific ops shouldn't be quantized (here resize op param is testified)
            assert not sim.qc_quantize_op_dict.get("const_scale", None)

    def test_groupnorm_exception_rule(self, tmp_dir):
        model = models_for_tests.model_with_exceptional_ops()
        quantsim_config = {
            "defaults": {
                "hw_version": "V73",
                "ops": {"is_output_quantized": "True"},
                "params": {"is_quantized": "True", "is_symmetric": "True"},
                "per_channel_quantization": "True",
                "strict_symmetric": "False",
                "unsigned_symmetric": "False",
            },
            "params": {"bias": {"is_quantized": "False"}},
            "op_type": {
                "GroupNormalization": {
                    "per_channel_quantization": "False",
                    "params": {"bias": {"is_quantized": "True"}},
                },
            },
            "supergroups": [],
            "model_input": {"is_input_quantized": "True"},
            "model_output": {"is_output_quantized": "True"},
        }

        quantsim_config_path = os.path.join(tmp_dir, "quantsim_config.json")
        with open(quantsim_config_path, "w") as f:
            json.dump(quantsim_config, f)

        sim = QuantizationSimModel(
            model,
            param_type="int8",
            activation_type="int16",
            config_file=quantsim_config_path,
        )

        def model_inputs():
            for _ in range(5):
                yield make_dummy_input(model)

        sim.compute_encodings(model_inputs())
        sim.export(tmp_dir, "conv_matmul_groupnorm_model")

        with open(
            os.path.join(tmp_dir, "conv_matmul_groupnorm_model.encodings")
        ) as json_file:
            encoding_data = json.load(json_file)
            param_encodings = {
                encoding["name"]: encoding
                for encoding in encoding_data["param_encodings"]
            }
            groupnorm_weight_enc = param_encodings["groupnorm_0.scale"]
            groupnorm_bias_enc = param_encodings["groupnorm_0.bias"]

            # groupnorm param-encodings should follow output-activation-encoding config
            assert groupnorm_weight_enc["bw"] == 16
            assert groupnorm_weight_enc["is_sym"] is False

            assert groupnorm_bias_enc["bw"] == 16
            assert groupnorm_bias_enc["is_sym"] is False

    @pytest.mark.parametrize("fuse_supergroups", [True, False])
    def test_layernorm_exception_rule(self, fuse_supergroups):
        """
        Given: HTP quantsim config
        When: Set layernorm weight to int16
        Then: Set layernorm weight should be symmetric
        """
        model = layernorm_model()
        if fuse_supergroups:
            model = _fuse_all_supergroups(model)
        sim = aimet_onnx.QuantizationSimModel(
            model,
            param_type=aimet_onnx.int16,
            activation_type=aimet_onnx.int16,
            config_file="htp_v81",
        )
        assert sim.qc_quantize_op_dict["layernorm.scale"].use_symmetric_encodings

        model = test_models.layernorm_model()
        sim = aimet_onnx.QuantizationSimModel(
            model,
            param_type=aimet_onnx.int16,
            activation_type=aimet_onnx.int16,
            config_file="htp_v81",
        )
        assert sim.qc_quantize_op_dict["layer_norm.weight"].use_symmetric_encodings

        """
        Given: HTP quantsim config
        When: Set layernorm weight to int8
        Then: Set layernorm weight should be asymmetric
        """
        model = layernorm_model()
        sim = aimet_onnx.QuantizationSimModel(
            model,
            param_type=aimet_onnx.int8,
            activation_type=aimet_onnx.int8,
            config_file="htp_v81",
        )
        assert not sim.qc_quantize_op_dict["layernorm.scale"].use_symmetric_encodings

        model = test_models.layernorm_model()
        sim = aimet_onnx.QuantizationSimModel(
            model,
            param_type=aimet_onnx.int8,
            activation_type=aimet_onnx.int8,
            config_file="htp_v81",
        )
        assert not sim.qc_quantize_op_dict["layer_norm.weight"].use_symmetric_encodings

    def test_layernorm_exception_rule_float_weights(self, tmp_path):
        model = layernorm_model()
        sim = aimet_onnx.QuantizationSimModel(
            model,
            param_type=aimet_onnx.float16,
            activation_type=aimet_onnx.int8,
            config_file="htp_v81",
        )
        for quantizer in sim.qc_quantize_op_dict.values():
            assert not (
                quantizer.bitwidth == 8
                and quantizer.data_type == QuantizationDataType.float
            )
        sim.compute_encodings([make_dummy_input(model)])
        sim.export(tmp_path, "model", encoding_version="2.0.0")
        sim.to_onnx_qdq()

    @pytest.mark.parametrize(
        "param_type", [aimet_onnx.int4, aimet_onnx.int8, aimet_onnx.int16]
    )
    @pytest.mark.parametrize("activation_type", [aimet_onnx.int8, aimet_onnx.int16])
    @pytest.mark.parametrize(
        "model_factory",
        [
            (lambda: standalone_groupnorm((1, 10, 8, 8))),
            (lambda: standalone_instancenorm((1, 10, 32))),
            (lambda: test_models.rmsnorm_model(dim=32)),
        ],
    )
    def test_norm_param_bitwidth_follows_output(
        self, model_factory, param_type, activation_type
    ):
        """
        Given: Normalization model with various param/activation bitwidth combinations
        Then: Param quantizer bitwidth should follow output quantizer bitwidth
        """
        model = model_factory()
        sim = QuantizationSimModel(
            model,
            param_type=param_type,
            activation_type=activation_type,
            config_file="htp_v81",
        )
        for op in sim.connected_graph.ordered_ops:
            if op.type not in (
                "GroupNormalization",
                "InstanceNormalization",
                "RMSNormalization",
            ):
                continue
            assert (
                sim.qc_quantize_op_dict[op.inputs[1].name].bitwidth
                == activation_type.bits
            )

    @pytest.mark.parametrize(
        "param_type", [aimet_onnx.int4, aimet_onnx.int8, aimet_onnx.int16]
    )
    @pytest.mark.parametrize("activation_type", [aimet_onnx.int8, aimet_onnx.int16])
    @pytest.mark.parametrize(
        "model_factory",
        [
            (lambda: standalone_layernorm((1, 10, 32))),
            (lambda: standalone_batchnorm((10, 10, 8, 8))),
        ],
    )
    @pytest.mark.parametrize("config_file", ["htp_v68", "htp_v81"])
    def test_layernorm_batchnorm_param_bitwidth(
        self, model_factory, param_type, activation_type, config_file
    ):
        """
        Given: LayerNorm/BatchNorm model with various param/activation bitwidth combinations
        Then: Param quantizer bitwidth should NOT follow output bitwidth.
              Pre-V73 hardware caps weights at 8-bit; otherwise it stays at param_type bw (>= 8).
        """
        model = model_factory()
        sim = QuantizationSimModel(
            model,
            param_type=param_type,
            activation_type=activation_type,
            config_file=config_file,
        )
        expected_bw = (
            8
            if config_file in ("htp_v66", "htp_v68", "htp_v69")
            else max(param_type.bits, 8)
        )
        for op in sim.connected_graph.ordered_ops:
            if op.type not in ("LayerNormalization", "BatchNormalization"):
                continue
            assert sim.qc_quantize_op_dict[op.inputs[1].name].bitwidth == expected_bw

    @pytest.mark.parametrize(
        "model_factory, weight_name",
        [
            (lambda: standalone_batchnorm((10, 10, 8, 8)), "batchnorm.weight"),
            (lambda: standalone_layernorm((1, 10, 32)), "scale"),
        ],
    )
    def test_norm_symmetric_exception_rule(self, model_factory, weight_name):
        """
        Given: HTP quantsim config with normalization op
        When: param_type=int16, weight should be symmetric
        When: param_type=int8, weight should be asymmetric
        """
        model = model_factory()
        sim = QuantizationSimModel(
            model,
            param_type=aimet_onnx.int16,
            activation_type=aimet_onnx.int16,
            config_file="htp_v81",
        )
        assert sim.qc_quantize_op_dict[weight_name].use_symmetric_encodings

        model = model_factory()
        sim = QuantizationSimModel(
            model,
            param_type=aimet_onnx.int8,
            activation_type=aimet_onnx.int8,
            config_file="htp_v81",
        )
        assert not sim.qc_quantize_op_dict[weight_name].use_symmetric_encodings

    def test_matmul_v73_lower_exception_rule(self, tmp_dir):
        model = models_for_tests.model_with_exceptional_ops()
        quantsim_config = {
            "defaults": {
                "hw_version": "V66",
                "ops": {"is_output_quantized": "True"},
                "params": {"is_quantized": "True", "is_symmetric": "False"},
                "per_channel_quantization": "True",
                "strict_symmetric": "False",
                "unsigned_symmetric": "False",
            },
            "params": {"bias": {"is_quantized": "False"}},
            "op_type": {},
            "supergroups": [],
            "model_input": {"is_input_quantized": "True"},
            "model_output": {"is_output_quantized": "True"},
        }

        quantsim_config_path = os.path.join(tmp_dir, "quantsim_config.json")
        with open(quantsim_config_path, "w") as f:
            json.dump(quantsim_config, f)

        sim = QuantizationSimModel(
            model,
            param_type="int16",
            activation_type="int8",
            config_file=quantsim_config_path,
        )

        dummy_tensor = make_dummy_input(model)
        sim.compute_encodings([dummy_tensor])
        sim.export(tmp_dir, "conv_matmul_groupnorm_model")

        with open(
            os.path.join(tmp_dir, "conv_matmul_groupnorm_model.encodings")
        ) as json_file:
            encoding_data = json.load(json_file)
            activation_encodings = {
                encoding["name"]: encoding
                for encoding in encoding_data["activation_encodings"]
            }
            matmul_second_input = activation_encodings["matmul_0.weight"]

            # matmul's second input encoding should be of 8 bitwidth and symmetric
            assert matmul_second_input["bw"] == 8
            assert matmul_second_input["is_sym"] is True

    def test_matmul_v73_lower_exception_rule_fp16(self, tmp_dir):
        model = models_for_tests.model_with_exceptional_ops()
        quantsim_config = {
            "defaults": {
                "hw_version": "V66",
                "ops": {"is_output_quantized": "True"},
                "params": {"is_quantized": "True", "is_symmetric": "False"},
                "per_channel_quantization": "True",
                "strict_symmetric": "False",
                "unsigned_symmetric": "False",
            },
            "params": {"bias": {"is_quantized": "False"}},
            "op_type": {},
            "supergroups": [],
            "model_input": {"is_input_quantized": "True"},
            "model_output": {"is_output_quantized": "True"},
        }

        quantsim_config_path = os.path.join(tmp_dir, "quantsim_config.json")
        with open(quantsim_config_path, "w") as f:
            json.dump(quantsim_config, f)

        sim = QuantizationSimModel(
            model,
            param_type="int4",
            activation_type="float16",
            config_file=quantsim_config_path,
        )

        for name in sim.activation_names:
            quantizer = sim.qc_quantize_op_dict[name]
            assert quantizer.data_type == QuantizationDataType.float
            assert quantizer.bitwidth == 16

    @pytest.mark.parametrize(
        "model_factory",
        [
            models_for_tests.model_with_exceptional_ops,
            lambda: models_for_tests.build_dummy_model(),
            lambda: models_for_tests.single_residual_model().model,
            lambda: models_for_tests.transposed_conv_model().model,
            lambda: models_for_tests.instance_norm_model().model,
            lambda: models_for_tests.layernorm_model(),
            lambda: models_for_tests.dynamic_matmul_model(1),
            lambda: models_for_tests.matmul_with_constant_first_input(),
            lambda: test_models.rmsnorm_model(dim=32),
        ],
    )
    @pytest.mark.parametrize(
        "param_type, activation_type",
        [
            ("int4", "int16"),
            ("int8", "int16"),
            ("int8", "int8"),
            ("int4", "float16"),
        ],
    )
    @pytest.mark.parametrize("config_file", [None, "htp_v68", "htp_v81"])
    def test_quantsim_exception_rules_idempotency(
        self, model_factory, param_type, activation_type, config_file
    ):
        model = model_factory()
        sim_1 = QuantizationSimModel(
            copy.deepcopy(model),
            param_type=param_type,
            activation_type=activation_type,
            config_file=config_file,
        )
        sim_2 = QuantizationSimModel(
            model,
            param_type=param_type,
            activation_type=activation_type,
            config_file=config_file,
        )
        _assert_sim_equal(sim_1, sim_2)
        # Applying exception rules a second time should not change configuration
        sim_1._apply_exception_rules()
        _assert_sim_equal(sim_1, sim_2)

    @pytest.mark.cuda
    def test_quantsim_with_bfloat16_internal_values(self, tmp_dir):
        """
        Given: Model with internal bfloat16 tensors
        When: Instantiate quantsim
        Then: Quantizer placement is the same as for pure float32 model
        """
        if not "CUDAExecutionProvider" in ort.get_available_providers():
            pytest.skip("CUDA EP not available")

        np.random.seed(0)
        fp32_model = models_for_tests.simple_mlp_model(torch.float32)
        bf16_model = models_for_tests.simple_mlp_model(torch.bfloat16)

        def build_sim(model):
            return QuantizationSimModel(
                model,
                providers=CUDA_PROVIDERS,
                param_type=aimet_onnx.int8,
                activation_type=aimet_onnx.int8,
                quant_scheme=QuantScheme.min_max,
            )

        fp32_sim = build_sim(fp32_model)
        bf16_sim = build_sim(bf16_model)

        fp32_enabled = {
            name for name, q in fp32_sim.qc_quantize_op_dict.items() if q.enabled
        }
        bf16_enabled = {
            name for name, q in bf16_sim.qc_quantize_op_dict.items() if q.enabled
        }
        assert fp32_enabled == bf16_enabled

        """
        When: Calibrate with bfloat16
        Then: Encodings are close to fp32 encodings for equivalent model
        """
        dummy_input = make_dummy_input(fp32_model)
        fp32_sim.compute_encodings([dummy_input])
        bf16_sim.compute_encodings([dummy_input])

        # Weight encodings are comparable across the two sims (same tensor
        # names, same values up to bf16 precision).
        weight_names = fp32_enabled.intersection(set(fp32_sim.param_names))
        for name in weight_names:
            fp32_enc = fp32_sim.qc_quantize_op_dict[name].get_encodings()[0]
            bf16_enc = bf16_sim.qc_quantize_op_dict[name].get_encodings()[0]
            assert np.isclose(fp32_enc.min, bf16_enc.min, atol=0.05), name
            assert np.isclose(fp32_enc.max, bf16_enc.max, atol=0.05), name

        # Inference produces fp32 outputs of matching shape and close to fp32 sim.
        fp32_out = fp32_sim.session.run(None, dummy_input)[0]
        bf16_out = bf16_sim.session.run(None, dummy_input)[0]
        assert np.allclose(fp32_out, bf16_out, atol=0.1)

        """
        When: Export bfloat16 model
        Then: Export contains same tensor encodings as equivalent float32 model
        """
        bf16_sim.export(tmp_dir, "bf16_sim", encoding_version="2.0.0")
        fp32_sim.export(tmp_dir, "fp32_sim", encoding_version="2.0.0")
        with open(os.path.join(tmp_dir, "bf16_sim.encodings")) as f:
            bf16_encodings_dict = json.load(f)
        with open(os.path.join(tmp_dir, "fp32_sim.encodings")) as f:
            fp32_encodings_dict = json.load(f)

        bf16_encoding_names = {e["name"] for e in bf16_encodings_dict["encodings"]}
        fp32_encoding_names = {e["name"] for e in fp32_encodings_dict["encodings"]}
        assert bf16_encoding_names == fp32_encoding_names

    @pytest.mark.cuda
    def test_quantsim_with_bfloat16_inputs_and_outputs(self):
        """
        Given: Model whose graph inputs and outputs are bfloat16
        When: Instantiate quantsim on CUDA
        Then: Quantizer placement is the same as for the equivalent float32 model
        """
        if not "CUDAExecutionProvider" in ort.get_available_providers():
            pytest.skip("CUDA EP not available")

        fp32_model = models_for_tests.simple_mlp_model(torch.float32)
        bf16_model = models_for_tests.simple_mlp_model(
            torch.bfloat16, io_dtype=torch.bfloat16
        )
        assert all(
            io.type.tensor_type.elem_type == onnx.TensorProto.BFLOAT16
            for io in (*bf16_model.graph.input, *bf16_model.graph.output)
        )

        def build_sim(model):
            return QuantizationSimModel(
                model,
                providers=CUDA_PROVIDERS,
                param_type=aimet_onnx.int8,
                activation_type=aimet_onnx.int8,
                quant_scheme=QuantScheme.min_max,
            )

        fp32_sim = build_sim(fp32_model)
        bf16_sim = build_sim(bf16_model)

        fp32_enabled = {
            name for name, q in fp32_sim.qc_quantize_op_dict.items() if q.enabled
        }
        bf16_enabled = {
            name for name, q in bf16_sim.qc_quantize_op_dict.items() if q.enabled
        }
        assert fp32_enabled == bf16_enabled

        """
        When: Calibrate with bfloat16 numpy inputs
        Then: Every enabled quantizer is initialized, with encodings close to the
              equivalent float32 model's
        """
        rng = np.random.default_rng(0)
        fp32_inputs = [
            {"input": rng.standard_normal((4, 16)).astype(np.float32)} for _ in range(4)
        ]
        bf16_inputs = [
            {"input": item["input"].astype(ml_dtypes.bfloat16)} for item in fp32_inputs
        ]
        fp32_sim.compute_encodings(fp32_inputs)
        bf16_sim.compute_encodings(bf16_inputs)

        for name in bf16_enabled:
            assert bf16_sim.qc_quantize_op_dict[name].is_initialized(), name
            fp32_enc = fp32_sim.qc_quantize_op_dict[name].get_encodings()[0]
            bf16_enc = bf16_sim.qc_quantize_op_dict[name].get_encodings()[0]
            assert np.isclose(fp32_enc.min, bf16_enc.min, atol=0.05), name
            assert np.isclose(fp32_enc.max, bf16_enc.max, atol=0.05), name

        """
        When: Calibrate through a forward pass callback using run_with_ort_values
        Then: Encodings match calibrating with the list of bfloat16 inputs
        """
        expected = {
            name: bf16_sim.qc_quantize_op_dict[name].get_encodings()[0]
            for name in bf16_enabled
        }

        def forward_pass(session):
            for item in bf16_inputs:
                ort_inputs = {
                    name: ort.OrtValue.ortvalue_from_numpy_with_onnx_type(
                        value.view(np.uint16), onnx.TensorProto.BFLOAT16
                    )
                    for name, value in item.items()
                }
                session.run_with_ort_values(None, ort_inputs)

        bf16_sim.compute_encodings(forward_pass)

        for name in bf16_enabled:
            enc = bf16_sim.qc_quantize_op_dict[name].get_encodings()[0]
            assert np.isclose(enc.min, expected[name].min), name
            assert np.isclose(enc.max, expected[name].max), name

        """
        When: Calibrate with bfloat16 or float32 inputs
        Then: The session runs through IOBinding with outputs left on the GPU
        """
        for sim, inputs, output_type in (
            (bf16_sim, bf16_inputs, "tensor(bfloat16)"),
            (fp32_sim, fp32_inputs, "tensor(float)"),
        ):
            bindings = []
            original_io_binding = sim.session.io_binding

            def recording_io_binding():
                binding = original_io_binding()
                bindings.append(binding)
                return binding

            with patch.object(sim.session, "io_binding", recording_io_binding):
                sim.compute_encodings(inputs)

            assert len(bindings) == len(inputs)
            for binding in bindings:
                outputs = binding.get_outputs()
                assert [o.device_name() for o in outputs] == ["cuda"]
                assert [o.data_type() for o in outputs] == [output_type]

    @pytest.mark.cuda
    def test_bfloat16_model_defaults_to_cuda(self):
        """
        Given: A bfloat16 model, and a float32 one
        When: Build a sim without providers
        Then: The bfloat16 sim runs on CUDA, which it needs for bfloat16 kernels, and
              calibrates; the float32 sim keeps the CPU default
        """
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            pytest.skip("CUDA EP not available")

        bf16_sim = QuantizationSimModel(
            models_for_tests.simple_mlp_model(torch.bfloat16),
            param_type=aimet_onnx.int8,
            activation_type=aimet_onnx.int16,
        )
        assert bf16_sim.providers == ["CUDAExecutionProvider", "CPUExecutionProvider"]
        bf16_sim.compute_encodings(
            [{"input": np.random.randn(4, 16).astype(np.float32)}]
        )

        fp32_sim = QuantizationSimModel(
            models_for_tests.simple_mlp_model(torch.float32)
        )
        assert fp32_sim.providers == ["CPUExecutionProvider"]

    def test_bfloat16_model_without_cuda_warns(self, caplog):
        """
        Given: A bfloat16 model, with no CUDA execution provider available
        When: Build a sim without providers
        Then: It warns that the CPU execution provider lacks bfloat16 kernels
        """
        with (
            patch.object(
                ort, "get_available_providers", return_value=["CPUExecutionProvider"]
            ),
            caplog.at_level(logging.WARNING),
        ):
            providers = aimet_onnx.quantsim._default_providers(
                models_for_tests.simple_mlp_model(torch.bfloat16)
            )
        assert providers == ["CPUExecutionProvider"]
        assert "lacks bfloat16 kernels" in caplog.text

    def test_sim_of_model_with_declared_shapes_skips_shape_inference(self):
        """
        Given: A model which declares the dtype and shape of every tensor, as a dynamo export
               does (ONNX shape inference of an MoE with one If per expert takes minutes)
        When: A sim is created from it
        Then: 1) ONNX shape inference does not run, but it does for the model without them
              2) The sim is the sim of the model without declared shapes: same activations,
                 params, activation dtypes and quantizer settings, and the same outputs
        """
        model = models_for_tests.single_residual_model().model
        declared = onnx.shape_inference.infer_shapes(model)
        assert ir_utils.has_declared_types(onnx_ir.from_proto(declared), shapes=True)

        # A spy, not a mock that raises: ShapeInferencePass swallows errors of inference
        def build_sim(model):
            with patch.object(
                onnx.shape_inference,
                "infer_shapes",
                wraps=onnx.shape_inference.infer_shapes,
            ) as infer_shapes:
                return QuantizationSimModel(model), infer_shapes.called

        reference, inferred = build_sim(copy.deepcopy(model))
        assert inferred
        sim, inferred = build_sim(declared)
        assert not inferred

        assert sim.activation_names == reference.activation_names
        assert sim.param_names == reference.param_names
        assert sim.input_quantizers_name == reference.input_quantizers_name
        assert sim.activation_dtypes == reference.activation_dtypes
        assert {
            name: (q.enabled, q.bitwidth, q.use_symmetric_encodings)
            for name, q in sim.qc_quantize_op_dict.items()
        } == {
            name: (q.enabled, q.bitwidth, q.use_symmetric_encodings)
            for name, q in reference.qc_quantize_op_dict.items()
        }

        dummy_input = make_dummy_input(model)
        for each in (sim, reference):
            each.compute_encodings([dummy_input])
        for out, ref in zip(
            sim.session.run(None, dummy_input), reference.session.run(None, dummy_input)
        ):
            np.testing.assert_array_equal(out, ref)

    @pytest.mark.cuda
    def test_observe_bfloat16_activation_dtypes(self):
        """
        Given: A bfloat16 model that strict shape inference rejects (a bfloat16
               ConstantOfShape below opset 20), so the sim falls back to observing
               activation dtypes by running the model
        When: Build a sim on CUDA
        Then: The fallback runs on the sim's providers and reads the bfloat16 activations
        """
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            pytest.skip("CUDA EP not available")

        class _ZerosLikeModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = torch.nn.Linear(16, 16)

            def forward(self, x):
                h = self.fc(x.bfloat16())
                # Exports as a bfloat16 ConstantOfShape
                return (h + torch.zeros(h.shape[0], 16, dtype=torch.bfloat16)).float()

        buffer = io.BytesIO()
        torch.onnx.export(
            _ZerosLikeModel().bfloat16().eval(),
            torch.randn(4, 16),
            buffer,
            input_names=["input"],
            output_names=["output"],
            opset_version=17,
            dynamo=False,
            dynamic_axes={"input": {0: "batch"}},
        )
        model = onnx.load_from_string(buffer.getvalue())

        with patch.object(
            QuantizationSimModel,
            "_observe_activation_dtypes",
            autospec=True,
            side_effect=QuantizationSimModel._observe_activation_dtypes,
        ) as observe:
            sim = QuantizationSimModel(
                model,
                param_type=aimet_onnx.int8,
                activation_type=aimet_onnx.int16,
                providers=CUDA_PROVIDERS,
            )
        assert observe.called
        assert np.dtype(ml_dtypes.bfloat16) in set(sim.activation_dtypes.values())
        assert any(
            sim.qc_quantize_op_dict[name].enabled for name in sim.activation_names
        )

    @pytest.mark.cuda
    @pytest.mark.parametrize("encoding_version", ["1.0.0", "2.0.0", "2.1.0"])
    def test_export_with_bfloat16_inputs_and_outputs(self, tmp_dir, encoding_version):
        """
        Given: Calibrated sims of a bfloat16-I/O model and its float32 equivalent
        When: Export both
        Then: The bfloat16 model is exported with bfloat16 graph I/O and no quantizers,
              and its encodings match the float32 model's up to bfloat16 precision
        """
        if not "CUDAExecutionProvider" in ort.get_available_providers():
            pytest.skip("CUDA EP not available")

        rng = np.random.default_rng(0)
        fp32_inputs = [
            {"input": rng.standard_normal((4, 16)).astype(np.float32)} for _ in range(4)
        ]
        bf16_inputs = [
            {"input": item["input"].astype(ml_dtypes.bfloat16)} for item in fp32_inputs
        ]

        encodings = {}
        for name, model, inputs in (
            ("fp32", models_for_tests.simple_mlp_model(torch.float32), fp32_inputs),
            (
                "bf16",
                models_for_tests.simple_mlp_model(
                    torch.bfloat16, io_dtype=torch.bfloat16
                ),
                bf16_inputs,
            ),
        ):
            sim = QuantizationSimModel(
                model,
                providers=CUDA_PROVIDERS,
                param_type=aimet_onnx.int8,
                activation_type=aimet_onnx.int8,
                quant_scheme=QuantScheme.min_max,
            )
            sim.compute_encodings(inputs)
            sim.export(tmp_dir, name, encoding_version=encoding_version)
            with open(os.path.join(tmp_dir, f"{name}.encodings")) as f:
                encodings[name] = _encodings_by_name(json.load(f), encoding_version)

        exported = onnx.load(os.path.join(tmp_dir, "bf16.onnx"))
        assert all(
            io.type.tensor_type.elem_type == onnx.TensorProto.BFLOAT16
            for io in (*exported.graph.input, *exported.graph.output)
        )
        assert not any(node.op_type == "QcQuantizeOp" for node in exported.graph.node)
        ort.InferenceSession(
            os.path.join(tmp_dir, "bf16.onnx"), providers=CUDA_PROVIDERS
        )

        assert encodings["bf16"].keys() == encodings["fp32"].keys()
        for name, fp32_enc in encodings["fp32"].items():
            bf16_enc = encodings["bf16"][name]
            assert bf16_enc.keys() == fp32_enc.keys(), name
            scale_key = "y_scale" if encoding_version in ("2.0.0", "2.1.0") else "scale"
            np.testing.assert_allclose(
                _scales(bf16_enc, scale_key),
                _scales(fp32_enc, scale_key),
                rtol=0.02,
                err_msg=name,
            )

    def test_matmul_v73_higher_exception_rule(self, tmp_dir):
        model = models_for_tests.model_with_exceptional_ops()
        quantsim_config = {
            "defaults": {
                "hw_version": "V73",
                "ops": {"is_output_quantized": "True"},
                "params": {"is_quantized": "True", "is_symmetric": "False"},
                "per_channel_quantization": "True",
                "strict_symmetric": "False",
                "unsigned_symmetric": "False",
            },
            "params": {"bias": {"is_quantized": "False"}},
            "op_type": {},
            "supergroups": [],
            "model_input": {"is_input_quantized": "True"},
            "model_output": {"is_output_quantized": "True"},
        }

        quantsim_config_path = os.path.join(tmp_dir, "quantsim_config.json")
        with open(quantsim_config_path, "w") as f:
            json.dump(quantsim_config, f)

        sim = QuantizationSimModel(
            model,
            param_type="int8",
            activation_type="int16",
            config_file=quantsim_config_path,
        )

        dummy_tensor = make_dummy_input(model)
        sim.compute_encodings([dummy_tensor])
        sim.export(tmp_dir, "conv_matmul_groupnorm_model")

        with open(
            os.path.join(tmp_dir, "conv_matmul_groupnorm_model.encodings")
        ) as json_file:
            encoding_data = json.load(json_file)
            activation_encodings = {
                encoding["name"]: encoding
                for encoding in encoding_data["activation_encodings"]
            }
            matmul_second_input = activation_encodings["matmul_0.weight"]

            # if matmul's second input is 16bw then first input should also be 16bw
            assert matmul_second_input["is_sym"] is True

    @pytest.mark.parametrize("config_file", ["htp_v68", "htp_v81"])
    def test_matmul_exception_rule_float_second_input(self, config_file):
        """
        Given: Dynamic MatMul whose second input is quantized to float16
        When: Apply exception rules
        Then: Precision of both inputs is unchanged
        """
        sim = QuantizationSimModel(
            models_for_tests.dynamic_matmul_model(1), config_file=config_file
        )
        matmul = next(
            op
            for op in sim.connected_graph.get_all_ops().values()
            if op.type == "MatMul"
        )
        first_input, second_input = matmul.inputs[0].name, matmul.inputs[1].name
        sim.set_tensor_precision(second_input, aimet_onnx.float16)
        first_input_precision = sim._get_enabled_quantizer(first_input).precision()

        sim._apply_exception_rules()

        assert (
            sim._get_enabled_quantizer(first_input).precision() == first_input_precision
        )
        assert (
            sim._get_enabled_quantizer(second_input).precision() == aimet_onnx.float16
        )

    def test_matmul_v73_exception_rule_matmul_branch(self, tmp_dir):
        model = models_for_tests.add_matmul_model()
        quantsim_config = {
            "defaults": {
                "hw_version": "V73",
                "ops": {"is_output_quantized": "True"},
                "params": {"is_quantized": "True", "is_symmetric": "False"},
                "per_channel_quantization": "True",
                "strict_symmetric": "False",
                "unsigned_symmetric": "False",
            },
            "params": {},
            "op_type": {"Gather": {"is_output_quantized": "False"}},
            "supergroups": [],
            "model_input": {"is_input_quantized": "True"},
            "model_output": {},
        }

        quantsim_config_path = os.path.join(tmp_dir, "quantsim_config.json")
        with open(quantsim_config_path, "w") as f:
            json.dump(quantsim_config, f)

        sim = QuantizationSimModel(
            model,
            param_type="int16",
            activation_type="int16",
            path=tmp_dir,
            config_file=quantsim_config_path,
        )

        dummy_tensor = {
            "input": np.random.rand(3, 3).astype(np.float32),
            "input_2": np.random.rand(3, 3).astype(np.float32),
        }
        sim.compute_encodings([dummy_tensor])

        quantizer_1 = sim.qc_quantize_op_dict.get("added_output")
        assert quantizer_1.bitwidth == 16
        assert quantizer_1.use_symmetric_encodings
        assert len(quantizer_1.encodings) == 1

    @pytest.mark.parametrize(
        "model",
        (
            models_for_tests.pointwise_conv1d((1, 64, 32)),
            models_for_tests.conv_model(
                (64, 64, 3, 3), (1, 64, 32, 32), (1, 64, 32, 32), transpose=False
            ),
            models_for_tests.pointwise_conv3d((1, 64, 32, 32, 4)),
        ),
    )
    def test_blockwise_quantization_conv(self, model):
        block_size = 16
        sim = QuantizationSimModel(model)
        set_blockwise_quantization_for_weights(
            sim, "Conv", 4, True, block_size=block_size, strict=True
        )
        dummy_input = make_dummy_input(model)

        sim.compute_encodings([dummy_input])

        weight_quantizer = sim.get_qc_quantize_op()["weight"]
        assert weight_quantizer.quant_info.blockSize == block_size
        assert weight_quantizer.quant_info.usePerChannelMode
        assert weight_quantizer.quant_info.blockAxis == 1
        assert len(weight_quantizer.encodings) == 64 * 64 / block_size

    @pytest.mark.parametrize(
        "model",
        (
            models_for_tests.pointwise_convtranspose1d((1, 64, 32)),
            models_for_tests.conv_model(
                (64, 64, 3, 3), (1, 64, 32, 32), (1, 64, 32, 32), transpose=True
            ),
            models_for_tests.pointwise_convtranspose3d((1, 64, 32, 32, 4)),
        ),
    )
    def test_blockwise_quantization_convtranspose(self, model):
        block_size = 16
        sim = QuantizationSimModel(model)
        set_blockwise_quantization_for_weights(
            sim, "ConvTranspose", 4, True, block_size=block_size, strict=True
        )
        dummy_input = make_dummy_input(model)

        sim.compute_encodings([dummy_input])

        weight_quantizer = sim.get_qc_quantize_op()["weight"]
        assert weight_quantizer.quant_info.blockSize == block_size
        assert weight_quantizer.quant_info.usePerChannelMode
        assert weight_quantizer.quant_info.blockAxis == 0
        assert len(weight_quantizer.encodings) == 64 * 64 / block_size

    @pytest.mark.parametrize(
        "model",
        (
            models_for_tests.weight_gemm_model(
                in_features=16, out_features=32, transposed_weight=False
            ),
            models_for_tests.weight_gemm_model(
                in_features=16, out_features=32, transposed_weight=True
            ),
            models_for_tests.weight_matmul_model(in_features=16, out_features=32),
        ),
    )
    def test_blockwise_quantization_matmul(self, model):
        block_size = 4
        input_features = model.graph.input[0].type.tensor_type.shape.dim[-1].dim_value
        output_features = model.graph.output[0].type.tensor_type.shape.dim[-1].dim_value
        transposed_weight = model.graph.initializer[0].dims[0] == output_features
        sim = QuantizationSimModel(model)
        set_blockwise_quantization_for_weights(
            sim, ("MatMul", "Gemm"), 4, True, block_size=block_size, strict=True
        )
        dummy_input = make_dummy_input(model)

        sim.compute_encodings([dummy_input])

        weight_quantizer = sim.get_qc_quantize_op()["weight"]
        assert (
            len(weight_quantizer.encodings)
            == output_features * input_features / block_size
        )
        assert weight_quantizer.quant_info.usePerChannelMode
        assert weight_quantizer.quant_info.channelAxis == (
            0 if transposed_weight else 1
        )
        assert weight_quantizer.quant_info.blockAxis == (1 if transposed_weight else 0)
        assert weight_quantizer.quant_info.blockSize == block_size
        sim.session.run(None, dummy_input)

    def test_blockwise_quantization_with_dynamic_matmul(self):
        block_size = 2
        model = models_for_tests.dynamic_matmul_model(batch_size=1)
        sim = QuantizationSimModel(model)
        set_blockwise_quantization_for_weights(
            sim, ("MatMul", "Gemm"), 4, True, block_size=block_size
        )

        assert sim.qc_quantize_op_dict["linear.weight"].quant_info.blockSize == 2

        for name, quantizer in sim.qc_quantize_op_dict.items():
            if name != "linear.weight":
                # Blockwise quantization should only be enabled for the linear layer
                assert quantizer.quant_info.blockSize == 0

    def test_blockwise_quantization_nonstrict(self):
        model = models_for_tests.weight_matmul_model(in_features=16, out_features=32)
        sim = QuantizationSimModel(model)
        with pytest.raises(ValueError):
            set_blockwise_quantization_for_weights(
                sim, ("MatMul", "Gemm"), 4, True, block_size=7, strict=True
            )

        set_blockwise_quantization_for_weights(
            sim, ("MatMul", "Gemm"), 4, True, block_size=7, strict=False
        )

        weight_quantizer = sim.get_qc_quantize_op()["weight"]
        assert weight_quantizer.quant_info.blockSize == 0
        sim.session.run(None, make_dummy_input(model))

    def test_blockwise_quantization_excluded_ops(self):
        model = models_for_tests.weight_matmul_model(in_features=16, out_features=32)
        ops = [node for node in model.graph.node]
        excluded_ops = [ops[0].name]  # Exclude matmul, set_blockwise should be a no op
        sim = QuantizationSimModel(model)

        set_blockwise_quantization_for_weights(
            sim,
            ("MatMul", "Gemm"),
            4,
            True,
            block_size=7,
            strict=False,
            nodes_to_exclude=excluded_ops,
        )

        weight_quantizer = sim.get_qc_quantize_op()["weight"]
        assert weight_quantizer.quant_info.blockSize == 0
        sim.session.run(None, make_dummy_input(model))

    @pytest.mark.parametrize(
        "model, block_size",
        (
            (models_for_tests.single_residual_model(), 4),
            (test_models.linear_layer_model(), 64),
        ),
    )
    def test_blockwise_quantization(self, model, block_size, tmp_dir):
        dummy_input = make_dummy_input(model.model)
        bq_layers = ("MatMul", "Conv", "Gemm")
        bq_weights = set()

        for node in model.graph().node:
            if node.op_type in bq_layers:
                bq_weights.add(node.input[1])

        # Input shape is not compatible with block size
        bq_weights.remove(model.graph().node[0].input[1])

        sim = QuantizationSimModel(model)
        set_blockwise_quantization_for_weights(
            sim, ("MatMul", "Conv", "Gemm"), 8, True, block_size, strict=False
        )
        sim.compute_encodings([dummy_input])

        initializers = {param.name: param for param in sim.model.graph().initializer}

        for name, quantizer in sim.qc_quantize_op_dict.items():
            if not quantizer.enabled:
                continue

            param = initializers.get(name, None)

            if name in bq_weights:
                assert quantizer.quant_info.usePerChannelMode
                assert quantizer.quant_info.blockSize == block_size
                assert (
                    len(quantizer.encodings)
                    == param.dims[0] * param.dims[1] / block_size
                )
            elif quantizer.quant_info.usePerChannelMode:
                assert quantizer.quant_info.blockSize == 0
                assert len(quantizer.encodings) in tuple(param.dims)
            else:
                assert quantizer.quant_info.blockSize == 0
                assert len(quantizer.encodings) == 1

        sim.export(tmp_dir, "tmp_model")
        with open(os.path.join(tmp_dir, "tmp_model.encodings")) as f:
            encodings = json.load(f)

        for enc in encodings["param_encodings"]:
            quantizer = sim.qc_quantize_op_dict[enc["name"]]
            param = initializers[enc["name"]]
            if enc["name"] in bq_weights:
                assert len(enc["scale"]) == param.dims[0] * param.dims[1] / block_size
                assert enc["enc_type"] == "PER_BLOCK"
            elif quantizer.quant_info.usePerChannelMode:
                assert len(enc["scale"]) in tuple(param.dims)
                assert enc["enc_type"] == "PER_CHANNEL"
            else:
                assert len(enc["scale"]) == 1
                assert enc["enc_type"] == "PER_TENSOR"

        for enc in encodings["activation_encodings"]:
            assert len(enc["scale"]) == 1
            assert enc["enc_type"] == "PER_TENSOR"

    def test_model_with_initializers_as_activations(self, tmp_dir):
        model = models_for_tests.model_with_initializers_as_activations()
        sim = QuantizationSimModel(model, path=tmp_dir)

        def callback(session, dummy_input):
            session.run(None, dummy_input)

        dummy_tensor = {"model_input": np.random.rand(1, 3, 8, 8).astype(np.float32)}
        with aimet_onnx.compute_encodings(sim):
            callback(sim.session, dummy_tensor)

        sim.export(tmp_dir, "model_with_initializers_as_activations")

        with open(
            os.path.join(tmp_dir, "model_with_initializers_as_activations.encodings")
        ) as json_file:
            encoding_data = json.load(json_file)

        assert all(
            x in [i.name for i in model.graph.initializer]
            for x in ["add_input2", "mul_input2"]
        )
        activation_encodings = {
            encoding["name"]: encoding
            for encoding in encoding_data["activation_encodings"]
        }
        assert activation_encodings["add_input2"]
        assert activation_encodings["mul_input2"]

    @pytest.mark.parametrize("encoding_version", ["0.6.1", "1.0.0", "2.0.0", "2.1.0"])
    def test_load_float16_encodings(self, tmp_dir, encoding_version: str):
        model = models_for_tests.weight_matmul_model(10, 10)
        sim = QuantizationSimModel(
            model, param_type="float16", activation_type="float16"
        )
        sim.export(tmp_dir, "model", encoding_version=encoding_version)

        model = models_for_tests.weight_matmul_model(10, 10)
        sim = QuantizationSimModel(
            model, param_type="float16", activation_type="float16"
        )
        load_encodings_to_sim(
            sim, os.path.join(tmp_dir, "model.encodings"), strict=True
        )

    def test_gather_exception_rule_for_float_data(self, tmp_dir):
        model = models_for_tests.gather_op_model()
        quantsim_config = {
            "defaults": {
                "hw_version": "V73",
                "ops": {"is_output_quantized": "True"},
                "params": {"is_quantized": "True", "is_symmetric": "True"},
                "per_channel_quantization": "False",
                "strict_symmetric": "False",
                "unsigned_symmetric": "False",
            },
            "params": {},
            "op_type": {"Gather": {"is_output_quantized": "False"}},
            "supergroups": [],
            "model_input": {"is_input_quantized": "True"},
            "model_output": {},
        }

        with open(os.path.join(tmp_dir, "quantsim_config.json"), "w") as f:
            json.dump(quantsim_config, f)

        sim = QuantizationSimModel(
            model,
            param_type="int8",
            activation_type="int16",
            path=tmp_dir,
            config_file=os.path.join(tmp_dir, "quantsim_config.json"),
        )

        dummy_input = {"model_input": np.asarray([[0, 1, 2, 3]], dtype=np.int64)}
        sim.compute_encodings([dummy_input])
        sim.export(tmp_dir, "gather_model")

        with open(os.path.join(tmp_dir, "gather_model.encodings")) as json_file:
            encoding_data = json.load(json_file)
            activation_encodings = {
                encoding["name"]: encoding
                for encoding in encoding_data["activation_encodings"]
            }
            gather_weight_enc = activation_encodings["gather_weight"]

            # gather param-encodings should follow output-activation-encoding config
            assert gather_weight_enc["bw"] == 16
            assert gather_weight_enc["is_sym"] is False

    def test_gather_with_int_data(self, tmp_dir):
        model = models_for_tests.gather_op_with_int_data_model()
        quantsim_config = {
            "defaults": {
                "hw_version": "V73",
                "ops": {"is_output_quantized": "True"},
                "params": {"is_quantized": "True", "is_symmetric": "True"},
                "per_channel_quantization": "False",
                "strict_symmetric": "False",
                "unsigned_symmetric": "False",
            },
            "params": {},
            "op_type": {"Gather": {"is_output_quantized": "False"}},
            "supergroups": [],
            "model_input": {},
            "model_output": {},
        }

        with open(os.path.join(tmp_dir, "quantsim_config.json"), "w") as f:
            json.dump(quantsim_config, f)

        dummy_input = {"model_input": np.asarray([[0, 1, 2, 3]], dtype=np.int64)}

        sim = QuantizationSimModel(
            model,
            param_type="int8",
            activation_type="int16",
            path=tmp_dir,
            config_file=os.path.join(tmp_dir, "quantsim_config.json"),
        )

        sim.compute_encodings([dummy_input])
        sim.export(tmp_dir, "gather_model")

        with open(os.path.join(tmp_dir, "gather_model.encodings")) as json_file:
            encoding_data = json.load(json_file)
            activation_encoding_names = {
                encoding["name"] for encoding in encoding_data["activation_encodings"]
            }
            assert "gather_weight" not in activation_encoding_names

    @pytest.mark.parametrize(
        "model, block_size",
        (
            (models_for_tests.single_residual_model(), 4),
            (test_models.linear_layer_model(), 64),
        ),
    )
    def test_low_power_blockwise_quantization(self, model, block_size, tmp_dir):
        dummy_input = make_dummy_input(model.model)
        bq_layers = ("MatMul", "Conv", "Gemm")
        bq_weights = set()
        bitwidth = 4
        decompressed_bw = 8

        for node in model.graph().node:
            if node.op_type in bq_layers:
                bq_weights.add(node.input[1])

        # Input shape is not compatible with block size
        bq_weights.remove(model.graph().node[0].input[1])

        sim = QuantizationSimModel(model, param_type="int16", activation_type="int16")
        set_lpbq_for_params(
            sim,
            bitwidth,
            block_size,
            op_types=("MatMul", "Conv", "Gemm"),
            strict=False,
        )

        sim.compute_encodings([dummy_input])
        for name, quantizer in sim.qc_quantize_op_dict.items():
            if not quantizer.enabled:
                continue
            if name in bq_weights:
                assert isinstance(quantizer._scale_quantizer, LPBQScaleQuantizer)
                assert quantizer.quant_info.usePerChannelMode
                assert quantizer.quant_info.blockSize == block_size
                assert len(quantizer.encodings) > 1
            else:
                assert quantizer.quant_info.blockSize == 0

        sim.export(tmp_dir, "tmp_model", encoding_version="1.0.0")

        with open(os.path.join(tmp_dir, "tmp_model.encodings")) as f:
            encodings = json.load(f)

        for enc in encodings["param_encodings"]:
            if enc["name"] not in bq_weights:
                assert enc["enc_type"] in (
                    EncodingType.PER_TENSOR.name,
                    EncodingType.PER_CHANNEL.name,
                )
            else:
                assert enc["enc_type"] == EncodingType.LPBQ.name
                assert enc["compressed_bw"] == bitwidth
                assert enc["bw"] == decompressed_bw

    def test_low_power_blockwise_quantization_with_excluded_ops(self, tmp_dir):
        model = models_for_tests.single_residual_model()
        block_size = 4
        dummy_input = make_dummy_input(model.model)
        bq_layers = ["MatMul", "Conv", "Gemm"]
        bq_weights = set()
        bitwidth = 4
        decompressed_bw = 8
        ops = [node for node in model.graph().node]
        excluded_ops = [ops[3].name]  # Exclude conv3
        for node in model.graph().node:
            if node.name in excluded_ops:
                continue
            elif node.op_type in bq_layers:
                bq_weights.add(node.input[1])

        # Input shape is not compatible with block size
        bq_weights.remove(model.graph().node[0].input[1])

        sim = QuantizationSimModel(
            model, dummy_input, default_param_bw=16, default_activation_bw=16
        )
        set_lpbq_for_params(
            sim,
            bitwidth,
            block_size,
            strict=False,
            nodes_to_exclude=excluded_ops,
            op_types=bq_layers,
        )

        sim.compute_encodings(lambda session, _: session.run(None, dummy_input), None)
        assert len(bq_weights) == 3
        for name, quantizer in sim.qc_quantize_op_dict.items():
            if not quantizer.enabled:
                continue
            if name in bq_weights:
                assert isinstance(quantizer._scale_quantizer, LPBQScaleQuantizer)
                assert quantizer.quant_info.usePerChannelMode
                assert quantizer.quant_info.blockSize == block_size
                assert len(quantizer.encodings) > 1
            else:
                assert quantizer.quant_info.blockSize == 0

        sim.export(tmp_dir, "tmp_model", encoding_version="1.0.0")

        with open(os.path.join(tmp_dir, "tmp_model.encodings")) as f:
            encodings = json.load(f)

        for enc in encodings["param_encodings"]:
            if enc["name"] not in bq_weights:
                assert enc["enc_type"] in (
                    EncodingType.PER_TENSOR.name,
                    EncodingType.PER_CHANNEL.name,
                )
            else:
                assert enc["enc_type"] == EncodingType.LPBQ.name
                assert enc["compressed_bw"] == bitwidth
                assert enc["bw"] == decompressed_bw

    @pytest.mark.parametrize("lpbq", (True, False))
    @pytest.mark.parametrize(
        "model",
        (
            models_for_tests.weight_gemm_model(32, 32, transposed_weight=True),
            models_for_tests.weight_gemm_model(32, 32, transposed_weight=False),
            models_for_tests.weight_matmul_model(32, 32),
            models_for_tests.conv_model(
                (16, 16, 3, 3), (1, 16, 8, 8), (1, 16, 6, 6), transpose=False
            ),
            models_for_tests.conv_model(
                (16, 16, 3, 3), (1, 16, 8, 8), (1, 16, 10, 10), transpose=True
            ),
        ),
    )
    @pytest.mark.parametrize("encoding_version", ["1.0.0", "2.0.0", "2.1.0"])
    def test_bq_lpbq_export_import(self, tmp_dir, lpbq, model, encoding_version: str):
        """
        When: Import BQ/LPBQ weights for linear layer in 1.0.0 format
        Then: Loaded sim output should match original sim output
        """
        sim = QuantizationSimModel(
            copy.deepcopy(model), param_type="int8", activation_type="int16"
        )
        bq_layers = ("MatMul", "Gemm", "Conv", "ConvTranspose")
        if lpbq:
            set_grouped_blockwise_quantization_for_weights(
                sim, bq_layers, 4, 8, block_size=4, strict=False
            )
        else:
            set_blockwise_quantization_for_weights(
                sim, bq_layers, 4, True, block_size=4, strict=False
            )

        dummy_input = make_dummy_input(model)
        sim.compute_encodings([dummy_input])
        output = sim.session.run(None, dummy_input)[0]

        export_dir = tmp_dir + "/export_1.aimet"
        os.makedirs(export_dir, exist_ok=True)
        sim.export(export_dir, "tmp_model", encoding_version=encoding_version)

        sim_loaded = QuantizationSimModel(
            copy.deepcopy(model),
            param_type="int8",
            activation_type="int16",
        )

        load_encodings_to_sim(
            sim_loaded, os.path.join(export_dir, "tmp_model.encodings"), strict=False
        )

        output_loaded = sim_loaded.session.run(None, dummy_input)[0]

        assert np.array_equal(output, output_loaded)

    @pytest.mark.parametrize("lpbq", (True, False))
    @pytest.mark.parametrize(
        "model",
        (
            models_for_tests.weight_gemm_model(32, 32, transposed_weight=True),
            models_for_tests.weight_gemm_model(32, 32, transposed_weight=False),
            models_for_tests.weight_matmul_model(32, 32),
        ),
    )
    def test_bq_lpbq_linear_layer_1_0_0_export(self, tmp_dir, lpbq, model):
        """
        When: Export BQ/LPBQ weights for linear layer in 1.0.0 format
        Then: Scale values should always be ordered (channel_axis, block_axis) regardless of weight ordering
        """
        sim = QuantizationSimModel(
            copy.deepcopy(model), param_type="int8", activation_type="int16"
        )
        bq_layers = ("MatMul", "Gemm")
        if lpbq:
            set_grouped_blockwise_quantization_for_weights(
                sim, bq_layers, 4, 8, block_size=4, strict=False
            )
        else:
            set_blockwise_quantization_for_weights(
                sim, bq_layers, 4, True, block_size=4, strict=False
            )

        sim.compute_encodings([make_dummy_input(model)])
        sim.export(tmp_dir, "tmp_model", encoding_version="1.0.0")

        with open(os.path.join(tmp_dir, "tmp_model.encodings")) as f:
            encodings = json.load(f)

        weight_quantizer = sim.qc_quantize_op_dict["weight"]
        enc_shape = weight_quantizer._encoding_shape()
        tensor_shape = weight_quantizer.tensor_quantizer_params.tensor_shape
        channel_axis = weight_quantizer.quant_info.channelAxis

        for enc in encodings["param_encodings"]:
            if enc["name"] == "weight":
                # Exported encoding for linear layers should always be viewed as (channel_axis, -1)
                if lpbq:
                    block_int_scale = np.array(enc["per_block_int_scale"]).reshape(
                        tensor_shape[channel_axis], -1
                    )
                    channel_float_scale = np.array(enc["scale"]).reshape(
                        tensor_shape[channel_axis], -1
                    )
                    exported_scale = np.array(block_int_scale) * np.array(
                        channel_float_scale
                    )
                else:
                    exported_scale = np.array(enc["scale"]).reshape(
                        tensor_shape[channel_axis], -1
                    )

        quantizer_scale = np.array(
            [enc.delta for enc in weight_quantizer.get_encodings()]
        ).reshape(enc_shape)

        # If channel_axis is 0, scales should match directly
        # If channel_axis is 1, scales need to be transposed to match
        if channel_axis == 0:
            assert np.array_equal(exported_scale, quantizer_scale)
        else:
            assert np.array_equal(exported_scale.transpose((1, 0)), quantizer_scale)

    @pytest.mark.parametrize("lpbq", (True, False))
    def test_bq_lpbq_conv_transpose_layer_1_0_0_export(self, tmp_dir, lpbq):
        """
        When: Export BQ/LPBQ weights for convtranspose layer in 1.0.0 format
        Then: Scale values should always be ordered (block_axis, channel_axis)
        """
        model = models_for_tests.conv_model(
            (16, 16, 3, 3), (1, 16, 8, 8), (1, 16, 10, 10), transpose=True
        )
        sim = QuantizationSimModel(
            copy.deepcopy(model), param_type="int8", activation_type="int16"
        )
        bq_layers = ("ConvTranspose",)
        if lpbq:
            set_grouped_blockwise_quantization_for_weights(
                sim, bq_layers, 4, 8, block_size=4, strict=False
            )
        else:
            set_blockwise_quantization_for_weights(
                sim, bq_layers, 4, True, block_size=4, strict=False
            )

        sim.compute_encodings([make_dummy_input(model)])
        sim.export(tmp_dir, "tmp_model", encoding_version="1.0.0")

        with open(os.path.join(tmp_dir, "tmp_model.encodings")) as f:
            encodings = json.load(f)

        weight_quantizer = sim.qc_quantize_op_dict["weight"]
        enc_shape = weight_quantizer._encoding_shape()

        for enc in encodings["param_encodings"]:
            if enc["name"] == "weight":
                if lpbq:
                    block_int_scale = np.array(enc["per_block_int_scale"]).reshape(
                        enc_shape
                    )
                    channel_float_scale = np.array(enc["scale"]).reshape(1, -1, 1, 1)
                    exported_scale = np.array(block_int_scale) * np.array(
                        channel_float_scale
                    )
                else:
                    exported_scale = np.array(enc["scale"]).reshape(enc_shape)

        quantizer_scale = np.array(
            [enc.delta for enc in weight_quantizer.get_encodings()]
        ).reshape(enc_shape)
        assert np.array_equal(exported_scale, quantizer_scale)

    def test_lpbq_strict(self):
        model = models_for_tests.weight_matmul_model(in_features=16, out_features=32)
        sim = QuantizationSimModel(
            model,
            param_type="float16",
            activation_type="float16",
            config_file="default_config.json",
        )
        quantizers = set(sim.qc_quantize_op_dict.values())

        with pytest.raises(ValueError):
            set_lpbq_for_params(
                sim, 4, op_types=("MatMul", "Gemm"), block_size=7, strict=True
            )
        """
        When: Call block size is incompatible with weight shape
        Then: Original quantizer/quant_info should be unchanged from the call
        """
        set_lpbq_for_params(
            sim, 4, op_types=("MatMul", "Gemm"), block_size=7, strict=False
        )
        assert quantizers == set(sim.qc_quantize_op_dict.values())

        for quantizer in sim.qc_quantize_op_dict.values():
            assert quantizer.bitwidth == 16
            assert not quantizer.quant_info.usePerChannelMode
            assert quantizer.quant_info.blockSize == 0
            assert not quantizer.quant_info.isIntDataType

    # fmt: off
    @pytest.mark.parametrize("activation_type", [aimet_onnx.int8, aimet_onnx.int16])
    @pytest.mark.parametrize(
        "module_cls,        min, max, symmetric", [
        (torch.nn.Softmax,  0.0, 1.0, False),
        (torch.nn.Sigmoid,  0.0, 1.0, False),
        (torch.nn.Tanh,    -1.0, 1.0, True),
        (torch.sin,        -1.0, 1.0, True),
        (torch.cos,        -1.0, 1.0, True),
    ])
    # fmt: on
    def test_encoding_constraints(self, tmp_path, module_cls, min, max, symmetric, activation_type):
        """
        When: Create quantsim with HTP quantsim config
        Then:
          - Softmax and Sigmoid output quantizers should be fixed to [0, 1]
          - Tanh, Sin, Cos output quantizers should be fixed to [-1, 1]
        """
        if module_cls in (torch.sin, torch.cos):
            impl = module_cls
            class Wrapper(torch.nn.Module):
                def forward(self, x):
                    return impl(x)
            module_cls = Wrapper

        torch.onnx.export(
            module_cls(),
            (torch.randn(10, 10),),
            tmp_path / "model.onnx",
            input_names=["input"],
            output_names=["output"],
        )
        model = onnx.load(tmp_path / "model.onnx")
        sim = QuantizationSimModel(
            model, activation_type=activation_type, config_file="htp_v81"
        )
        sim.compute_encodings([make_dummy_input(model)])

        output_qtzr = sim.qc_quantize_op_dict["output"]
        output_enc = output_qtzr.get_encodings()[0]

        if symmetric:
            assert np.allclose(output_enc.max, max, atol=output_enc.delta)
            assert np.allclose(output_enc.min, min, atol=output_enc.delta)
            assert output_qtzr.use_symmetric_encodings
        else:
            assert output_enc.max == max
            assert output_enc.min == min
            assert not output_qtzr.use_symmetric_encodings

        """
        When: Switch output bitwidth from 8 to 16 or vice versa
        Then: Output encoding constraints should hold
        """
        if output_qtzr.bitwidth == 8:
            output_qtzr.set_bitwidth(16)
        else:
            output_qtzr.set_bitwidth(8)

        output_qtzr.compute_encodings()
        output_enc = output_qtzr.get_encodings()[0]

        if symmetric:
            assert np.allclose(output_enc.max, max, atol=output_enc.delta)
            assert np.allclose(output_enc.min, min, atol=output_enc.delta)
            assert output_qtzr.use_symmetric_encodings
        else:
            assert output_enc.max == max
            assert output_enc.min == min
            assert not output_qtzr.use_symmetric_encodings

    def test_matmul_3d_weight(self, tmp_dir):
        quantsim_config = {
            "defaults": {
                "ops": {"is_output_quantized": "True"},
                "params": {"is_quantized": "True", "is_symmetric": "True"},
                "per_channel_quantization": "True",
                "strict_symmetric": "False",
                "unsigned_symmetric": "False",
            },
            "params": {},
            "op_type": {},
            "supergroups": [],
            "model_input": {},
            "model_output": {},
        }
        config_name = os.path.join(tmp_dir, "quantsim_config.json")
        with open(config_name, "w") as f:
            json.dump(quantsim_config, f)
        model = models_for_tests.model_with_4d_matmul_weight()
        sim = QuantizationSimModel(model, config_file=config_name)
        sim.compute_encodings([make_dummy_input(model)])

        quantizer = sim.qc_quantize_op_dict["matmul_weight"]
        assert len(quantizer.get_encodings()) == model.graph.initializer[0].dims[-1]

        block_size = 8
        quantizer._enable_blockwise_quantization(block_size)
        sim.compute_encodings([make_dummy_input(model)])
        assert (
            len(quantizer.get_encodings())
            == model.graph.initializer[0].dims[-1]
            * model.graph.initializer[0].dims[-2]
            // block_size
        )

    @pytest.mark.cuda
    def test_quantsim_init_args(self):
        with pytest.raises(TypeError):
            QuantizationSimModel(single_residual_model(), rounding_mode="stochastic")

        sim = QuantizationSimModel(single_residual_model(), providers=CPU_PROVIDERS)
        assert sim.session.get_providers() == CPU_PROVIDERS

        sim = QuantizationSimModel(
            single_residual_model(), providers=CUDA_PROVIDERS
        )
        assert sim.session.get_providers() == CUDA_PROVIDERS

        providers = [
            ("CUDAExecutionProvider", {"cudnn_conv_algo_search": "DEFAULT"}),
            "CPUExecutionProvider",
        ]
        sim = QuantizationSimModel(single_residual_model(), providers=providers)
        assert sim.session.get_providers() == CUDA_PROVIDERS
        assert (
            sim.session.get_provider_options()["CUDAExecutionProvider"][
                "cudnn_conv_algo_search"
            ]
            == "DEFAULT"
        )

        dummy_input = make_dummy_input(single_residual_model().model)
        with pytest.warns(DeprecationWarning):
            QuantizationSimModel(single_residual_model(), dummy_input)

        with pytest.warns(DeprecationWarning):
            QuantizationSimModel(
                single_residual_model(), dummy_input, QuantScheme.min_max
            )

        with pytest.warns(DeprecationWarning):
            QuantizationSimModel(
                single_residual_model(), default_param_bw=8, default_activation_bw=16
            )

        with pytest.warns(DeprecationWarning):
            sim = QuantizationSimModel(single_residual_model(), use_cuda=True)
            assert "CUDAExecutionProvider" in sim.session.get_providers()

        with pytest.warns(DeprecationWarning):
            QuantizationSimModel(
                single_residual_model(),
                default_param_bw=16,
                default_activation_bw=16,
                default_data_type=QuantizationDataType.float,
            )

        with pytest.warns(DeprecationWarning):
            QuantizationSimModel(
                single_residual_model(), default_data_type=QuantizationDataType.int
            )

        with pytest.raises(RuntimeError):
            QuantizationSimModel(
                single_residual_model(),
                param_type="float16",
                activation_type="float16",
                default_data_type=QuantizationDataType.float,
            )

        with pytest.raises(RuntimeError):
            QuantizationSimModel(
                single_residual_model(), param_type="int4", default_param_bw=4
            )

        with pytest.raises(TypeError):
            QuantizationSimModel(single_residual_model(), unknown_arg=None)

        with pytest.raises(RuntimeError):
            QuantizationSimModel(single_residual_model(), param_type=qtype.float(6, 1))

    def test_quantsim_init_dtypes(self, tmp_dir):
        sim = QuantizationSimModel(
            single_residual_model(), param_type="int4", activation_type="float16"
        )
        for name in sim.activation_names:
            assert sim.qc_quantize_op_dict[name].data_type == QuantizationDataType.float
            assert sim.qc_quantize_op_dict[name].bitwidth == 16

        for name in sim.param_names:
            assert sim.qc_quantize_op_dict[name].data_type == QuantizationDataType.int
            assert sim.qc_quantize_op_dict[name].bitwidth == 4

        sim.compute_encodings([make_dummy_input(sim.model.model)])
        sim.export(tmp_dir, "model")

        sim = QuantizationSimModel(
            single_residual_model(),
            param_type=qtype.float(5, 10),
            activation_type=qtype.int(6),
        )
        for name in sim.activation_names:
            assert sim.qc_quantize_op_dict[name].data_type == QuantizationDataType.int
            assert sim.qc_quantize_op_dict[name].bitwidth == 6

        for name in sim.param_names:
            assert sim.qc_quantize_op_dict[name].data_type == QuantizationDataType.float
            assert sim.qc_quantize_op_dict[name].bitwidth == 16

    @pytest.mark.parametrize(
        "precision, max_representable", FP8_PRECISIONS_AND_MAX_REPRESENTABLE
    )
    def test_quantsim_fp8_cpu_smoke(self, precision, max_representable):
        """
        A whole sim built at an FP8 precision must configure every enabled quantizer as
        that precision and produce a valid symmetric scale (offset 0) for each after
        calibration. The grid must span the format's own max representable value, which
        is what distinguishes e4m3fn (448) from e5m2 (57344).
        """
        model = single_residual_model().model
        dummy_input = make_dummy_input(model)
        sim = QuantizationSimModel(
            copy.deepcopy(model),
            param_type=precision,
            activation_type=precision,
            providers=CPU_PROVIDERS,
        )
        quantizer_names = set(sim.param_names) | set(sim.activation_names)

        for name in quantizer_names:
            quantizer = sim.qc_quantize_op_dict[name]
            if not quantizer.enabled:
                continue

            assert quantizer.precision() == aimet_onnx.qtype.from_string(precision)
            assert quantizer.data_type == QuantizationDataType.float
            assert quantizer.bitwidth == 8
            assert not quantizer.quant_info.isIntDataType

        sim.compute_encodings([dummy_input])
        outputs = sim.session.run(None, dummy_input)

        assert outputs
        for name in quantizer_names:
            quantizer = sim.qc_quantize_op_dict[name]
            if not quantizer.enabled:
                continue

            encodings = quantizer.get_encodings()
            assert quantizer.is_initialized()
            assert encodings
            assert all(encoding.bw == 8 for encoding in encodings)
            assert all(encoding.delta > 0.0 for encoding in encodings)
            assert all(encoding.offset == 0.0 for encoding in encodings)
            # Scale is amax / max_representable, so max/delta recovers the format's
            # own max representable value rather than another FP8 format's.
            assert all(
                np.isclose(encoding.max / encoding.delta, max_representable)
                for encoding in encodings
            )

    @pytest.mark.parametrize(
        "precision, max_representable", FP8_PRECISIONS_AND_MAX_REPRESENTABLE
    )
    def test_quantsim_fp8_quantizes_on_own_grid(self, precision, max_representable):
        """
        A sim built at an FP8 precision must quantize-dequantize onto that format's grid
        and no other. Checking the encoding alone is not enough: it only pins down the
        max representable value, while the formats also differ in mantissa width (e4m3fn
        has 3 mantissa bits, e5m2 has 2), which shows up only in the rounded values.

        ml_dtypes is used as an independent reference for each grid.
        """
        reference_dtypes = {
            "float8e4m3fn": ml_dtypes.float8_e4m3fn,
            "float8e5m2": ml_dtypes.float8_e5m2,
        }
        model = single_residual_model().model
        dummy_input = make_dummy_input(model)
        sim = QuantizationSimModel(
            copy.deepcopy(model),
            param_type=precision,
            activation_type=precision,
            providers=CPU_PROVIDERS,
        )
        sim.compute_encodings([dummy_input])

        # Activation quantizers are per-tensor, so a single scale governs the whole grid
        act_name = next(
            name
            for name in sim.activation_names
            if sim.qc_quantize_op_dict[name].enabled
            and not sim.qc_quantize_op_dict[name].quant_info.usePerChannelMode
        )
        quantizer = sim.qc_quantize_op_dict[act_name]
        (encoding,) = quantizer.get_encodings()
        assert np.isclose(encoding.max / encoding.delta, max_representable)

        scale = np.float32(encoding.delta)
        # Multiples of the scale that round differently on the two grids. Kept well
        # inside the representable range so saturation cannot mask the rounding.
        tensor = (
            np.array([-3.7, -1.2, -1.1, 0.0, 1.1, 1.2, 3.7], dtype=np.float32) * scale
        )
        qdq_output = quantizer.quantize_dequantize(tensor)

        def on_grid(dtype):
            return (tensor / scale).astype(dtype).astype(np.float32) * scale

        assert np.array_equal(qdq_output, on_grid(reference_dtypes[precision]))

        # ...and demonstrably not on the other FP8 format's grid
        (other_precision,) = set(reference_dtypes) - {precision}
        assert not np.array_equal(
            qdq_output, on_grid(reference_dtypes[other_precision])
        )

    @pytest.mark.parametrize("precision", FP8_PRECISIONS)
    def test_quantsim_fp8_per_channel(self, precision):
        """FP8 must also work through the broadcast (per-channel) C++ QDQ path."""
        model = single_residual_model().model
        dummy_input = make_dummy_input(model)
        sim = QuantizationSimModel(
            copy.deepcopy(model),
            param_type=precision,
            activation_type=precision,
            config_file="htp_v81",
            providers=CPU_PROVIDERS,
        )

        per_channel_quantizers = [
            qtzr
            for qtzr in sim.qc_quantize_op_dict.values()
            if qtzr.enabled and qtzr.quant_info.usePerChannelMode
        ]
        assert per_channel_quantizers, "Expected htp_v81 to enable per-channel params"

        sim.compute_encodings([dummy_input])
        (output,) = sim.session.run(None, dummy_input)
        assert np.all(np.isfinite(output))

        for qtzr in per_channel_quantizers:
            encodings = qtzr.get_encodings()
            # One encoding per channel, each a positive FP8 scale with no offset
            assert len(encodings) > 1
            assert all(e.delta > 0.0 and e.offset == 0.0 for e in encodings)

    @pytest.mark.parametrize("precision", FP8_PRECISIONS)
    def test_quantsim_fp8_is_documented(self, precision):
        """FP8 is part of the public API once export and CUDA simulation are supported."""
        assert precision in QTYPE_ALIASES
        assert precision in QuantizationSimModel.__doc__

        model = single_residual_model().model
        sim = QuantizationSimModel(
            copy.deepcopy(model),
            param_type=precision,
            activation_type=precision,
            providers=CPU_PROVIDERS,
        )
        quantizer = sim.qc_quantize_op_dict[sim.param_names[0]]
        assert quantizer.precision() == aimet_onnx.qtype.from_string(precision)

    @pytest.mark.cuda
    @pytest.mark.parametrize("precision", FP8_PRECISIONS)
    def test_quantsim_fp8_accepts_cuda_provider(self, precision):
        """An FP8 sim of a conv graph should run under the CUDA provider."""
        with _seeded_rng():
            model = single_residual_model().model
            dummy_input = make_dummy_input(model)

        sim = QuantizationSimModel(
            copy.deepcopy(model),
            param_type=precision,
            activation_type=precision,
            config_file="htp_v81",
            providers=["CUDAExecutionProvider"],
        )
        sim.compute_encodings([dummy_input])

        assert {
            node.domain
            for node in sim.model.model.graph.node
            if node.op_type == "QcQuantizeOp"
        } == {"aimet.customop.cuda"}
        assert any(
            qtzr.enabled and qtzr.quant_info.usePerChannelMode
            for qtzr in sim.qc_quantize_op_dict.values()
        )

        (output,) = sim.session.run(None, dummy_input)
        assert np.all(np.isfinite(output))

        # Output is quantized: exactly representable as scale * fp8
        (encoding,) = sim.qc_quantize_op_dict[model.graph.output[0].name].get_encodings()
        scale = np.float32(encoding.delta)
        reference_dtype = {
            "float8e4m3fn": ml_dtypes.float8_e4m3fn,
            "float8e5m2": ml_dtypes.float8_e5m2,
        }[precision]
        on_grid = (output / scale).astype(reference_dtype).astype(np.float32) * scale
        assert np.array_equal(output, on_grid)

    @pytest.mark.cuda
    @pytest.mark.parametrize("precision", FP8_PRECISIONS)
    def test_quantsim_fp8_cuda_matches_cpu(self, precision):
        """
        FP8 simulation must give identical results on CPU and CUDA.

        Add and Mul are elementwise, so both providers feed every quantizer the same
        tensors; a conv graph could not be compared exactly, as cuDNN's accumulation
        order can round a value to either side of an FP8 boundary.
        """
        with _seeded_rng():
            model = elementwise_op_model().model
            dummy_input = make_dummy_input(model)

        sims = {}
        for tag, providers in (
            ("cpu", CPU_PROVIDERS),
            ("cuda", ["CUDAExecutionProvider"]),
        ):
            sim = QuantizationSimModel(
                copy.deepcopy(model),
                param_type=precision,
                activation_type=precision,
                quant_scheme="min_max",
                providers=providers,
            )
            sim.compute_encodings([dummy_input])
            sims[tag] = sim

        cuda_domains = {
            node.domain
            for node in sims["cuda"].model.model.graph.node
            if node.op_type == "QcQuantizeOp"
        }
        assert cuda_domains == {"aimet.customop.cuda"}

        quantized = 0
        for name, cpu_quantizer in sims["cpu"].qc_quantize_op_dict.items():
            if not cpu_quantizer.enabled:
                continue
            quantized += 1
            cuda_quantizer = sims["cuda"].qc_quantize_op_dict[name]
            assert [encoding.delta for encoding in cpu_quantizer.get_encodings()] == [
                encoding.delta for encoding in cuda_quantizer.get_encodings()
            ]
        assert quantized

        (expected,) = sims["cpu"].session.run(None, dummy_input)
        (actual,) = sims["cuda"].session.run(None, dummy_input)
        assert np.array_equal(actual, expected)

        (float_output,) = ort.InferenceSession(
            model.SerializeToString(), providers=CPU_PROVIDERS
        ).run(None, dummy_input)
        assert not np.array_equal(expected, float_output)

    @pytest.mark.parametrize("precision", FP8_PRECISIONS)
    def test_quantsim_fp8_exports_2_0_0_encodings(self, precision):
        """
        When: Export an FP8 sim in the 2.0.0 encoding format
        Then: Each encoding carries the float8 output_dtype and a scale, and no offset
        """
        with _seeded_rng():
            model = single_residual_model().model
            dummy_input = make_dummy_input(model)
        sim = QuantizationSimModel(
            copy.deepcopy(model),
            param_type=precision,
            activation_type=precision,
            providers=CPU_PROVIDERS,
        )
        sim.compute_encodings([dummy_input])

        with tempfile.TemporaryDirectory() as tmp_dir:
            sim.export(tmp_dir, "fp8_model", encoding_version="2.0.0")

            with open(os.path.join(tmp_dir, "fp8_model.encodings")) as f:
                encodings = json.load(f)["encodings"]

        assert encodings
        for encoding in encodings:
            assert encoding["output_dtype"] == precision
            assert np.all(np.array(encoding["y_scale"]) > 0)
            # FP8 quantize-dequantize is scale-only, so there is no zero point
            assert "offset" not in encoding
            assert encoding.get("y_zero_point", 0) == 0

    @pytest.mark.parametrize("precision", FP8_PRECISIONS)
    def test_quantsim_fp8_export_rejects_legacy_encoding_versions(self, precision):
        """
        The QNN 0.6.1/1.0.0 schemas describe integer affine grids and cannot represent a
        scaled float8 grid, so export must say so rather than emit a bogus integer
        encoding. 2.0.0 and onnx QDQ are the supported routes.
        """
        with _seeded_rng():
            model = single_residual_model().model
            dummy_input = make_dummy_input(model)
        sim = QuantizationSimModel(
            copy.deepcopy(model),
            param_type=precision,
            activation_type=precision,
            providers=CPU_PROVIDERS,
        )
        sim.compute_encodings([dummy_input])

        with tempfile.TemporaryDirectory() as tmp_dir:
            with pytest.raises(RuntimeError, match="cannot be exported to 1.0.0"):
                sim.export(tmp_dir, "fp8_model", encoding_version="1.0.0")

    @pytest.mark.parametrize("precision", FP8_PRECISIONS)
    def test_quantsim_fp8_encodings_round_trip(self, precision):
        """
        When: Export FP8 encodings and load them back into a fresh sim
        Then: The reloaded sim reproduces the original's output exactly
        """
        with _seeded_rng():
            model = single_residual_model().model
            dummy_input = make_dummy_input(model)
        sim = QuantizationSimModel(
            copy.deepcopy(model),
            param_type=precision,
            activation_type=precision,
            quant_scheme="min_max",
            providers=CPU_PROVIDERS,
        )
        sim.compute_encodings([dummy_input])
        (expected,) = sim.session.run(None, dummy_input)

        with tempfile.TemporaryDirectory() as tmp_dir:
            sim.export(tmp_dir, "fp8_model", encoding_version="2.0.0")
            reloaded = QuantizationSimModel(
                copy.deepcopy(model),
                param_type=precision,
                activation_type=precision,
                providers=CPU_PROVIDERS,
            )
            load_encodings_to_sim(
                reloaded, os.path.join(tmp_dir, "fp8_model.encodings")
            )

        (actual,) = reloaded.session.run(None, dummy_input)
        # FP8 quantize-dequantize is deterministic, so the reload must match exactly
        assert np.array_equal(actual, expected)

    def test_quantsim_fp8_load_reports_format_mismatch(self):
        """
        Loading e5m2 encodings into an e4m3fn sim must be reported rather than silently
        accepted. The 1.0.0 mismatch check cannot see this, since both formats are
        (float, 8), so the float8 load path compares precisions directly.
        """
        with _seeded_rng():
            model = single_residual_model().model
            dummy_input = make_dummy_input(model)
        sim = QuantizationSimModel(
            copy.deepcopy(model),
            param_type="float8e5m2",
            activation_type="float8e5m2",
            quant_scheme="min_max",
            providers=CPU_PROVIDERS,
        )
        sim.compute_encodings([dummy_input])

        with tempfile.TemporaryDirectory() as tmp_dir:
            sim.export(tmp_dir, "fp8_model", encoding_version="2.0.0")
            encoding_path = os.path.join(tmp_dir, "fp8_model.encodings")

            mismatched_sim = QuantizationSimModel(
                copy.deepcopy(model),
                param_type="float8e4m3fn",
                activation_type="float8e4m3fn",
                providers=CPU_PROVIDERS,
            )
            mismatches = load_encodings_to_sim(
                mismatched_sim, encoding_path, strict=False
            )

        assert mismatches
        assert all(
            info.dtype_mismatch == ("float8e4m3fn", "float8e5m2") for info in mismatches
        )

    @pytest.mark.parametrize("precision", FP8_PRECISIONS)
    def test_quantsim_fp8_load_reports_disabled_quantizer(self, precision):
        """
        An encoding provided for a disabled quantizer must be reported, matching what the
        generic (integer) path does. The float8 branch of the mismatch check bypasses the
        generic 1.0.0-based comparison, so it has to reproduce this case itself.
        """
        with _seeded_rng():
            model = single_residual_model().model
            dummy_input = make_dummy_input(model)
        sim = QuantizationSimModel(
            copy.deepcopy(model),
            param_type=precision,
            activation_type=precision,
            quant_scheme="min_max",
            providers=CPU_PROVIDERS,
        )
        sim.compute_encodings([dummy_input])

        with tempfile.TemporaryDirectory() as tmp_dir:
            sim.export(tmp_dir, "fp8_model", encoding_version="2.0.0")
            encoding_path = os.path.join(tmp_dir, "fp8_model.encodings")

            with open(encoding_path) as f:
                # Preserve file order so the choice below is deterministic
                encoded_names = [e["name"] for e in json.load(f)["encodings"]]

            reloaded = QuantizationSimModel(
                copy.deepcopy(model),
                param_type=precision,
                activation_type=precision,
                providers=CPU_PROVIDERS,
            )
            # Must currently be enabled, so that disabling it creates the mismatch
            disabled = next(
                name
                for name in encoded_names
                if name in reloaded.qc_quantize_op_dict
                and reloaded.qc_quantize_op_dict[name].enabled
            )
            reloaded.qc_quantize_op_dict[disabled].enabled = False

            mismatches = load_encodings_to_sim(reloaded, encoding_path, strict=False)

        reported = [info for info in mismatches if info.quantizer_name == disabled]
        assert reported
        assert reported[0].enabled_mismatch == (False, True)

    def test_compute_param_encodings(self):
        model = single_residual_model().model
        calibration_input = make_dummy_input(model)
        sim = QuantizationSimModel(copy.deepcopy(model))

        for quantizer in sim.qc_quantize_op_dict.values():
            assert not quantizer.is_initialized()

        """
        When: Call sim._compute_param_encodings()
        Then: 1) All param quantizers should be calibrated
              2) No activation quantizers should be calibrated
              3) Set of enabled quantizers should not change
        """
        enabled_quantizers = {
            name: quantizer
            for name, quantizer in sim.qc_quantize_op_dict.items()
            if quantizer.enabled
        }
        sim._compute_param_encodings()

        assert enabled_quantizers == {
            name: quantizer
            for name, quantizer in sim.qc_quantize_op_dict.items()
            if quantizer.enabled
        }

        for name, quantizer in enabled_quantizers.items():
            if name in sim.param_names:
                assert quantizer.is_initialized()

            else:
                assert not quantizer.is_initialized()

        """
        When: Call compute_encodings after sim._compute_param_encodings()
        Then: Encodings should be identical to just calling sim.compute_encodings
        """
        # Create an identical QuantizationSimModel
        sim_2 = QuantizationSimModel(copy.deepcopy(model))

        # Compute encodings for both sims using the same input
        sim.compute_encodings([calibration_input])
        sim_2.compute_encodings([calibration_input])

        # All encodings should be identical
        for name, quantizer in enabled_quantizers.items():
            quantizer_2 = sim_2.qc_quantize_op_dict[name]
            assert quantizer.export_encodings("2.0.0") == quantizer_2.export_encodings(
                "2.0.0"
            )

    def test_compute_param_encodings_overwrite(self):
        model = models_for_tests.weight_matmul_model()
        sim = QuantizationSimModel(model)
        sim.compute_encodings([make_dummy_input(sim.model.model)])

        weight_quantizer = sim.qc_quantize_op_dict["weight"]
        weight_encoding_unclipped = weight_quantizer.export_encodings("2.0.0")

        max_val = max(
            weight_quantizer.get_encodings()[0].max,
            -weight_quantizer.get_encodings()[0].min,
        )

        # Clip weight_quantizer encodings to a new value
        weight_quantizer.clip_and_recompute_encodings(0.5 * max_val)
        weight_encoding_clipped = weight_quantizer.export_encodings("2.0.0")

        """
        When: Compute param encodings with overwrite=False
        Then: Encoding for calibrated quantizer should not change
        """
        sim._compute_param_encodings(
            dummy_input=make_dummy_input(sim.model.model), overwrite=False
        )

        assert weight_quantizer.export_encodings("2.0.0") == weight_encoding_clipped

        """
        When: Compute param encodings with overwrite=True
        Then: Encoding for calibrated quantizer should be changed
        """
        sim._compute_param_encodings(
            dummy_input=make_dummy_input(sim.model.model), overwrite=True
        )
        weight_encoding = weight_quantizer.export_encodings("2.0.0")

        assert weight_encoding.keys() == weight_encoding_unclipped.keys()
        for key in weight_encoding:
            if key == "y_scale":
                assert np.allclose(weight_encoding[key], weight_encoding_unclipped[key])
            else:
                assert weight_encoding[key] == weight_encoding_unclipped[key]

    def test_get_enabled_quantizer(self):
        model = models_for_tests.diverse_ops()
        sim = QuantizationSimModel(model)

        quantizer = sim._get_enabled_quantizer("output")
        assert quantizer == sim.qc_quantize_op_dict["relu_output"]
        path = sim._get_path_to_effective_quantizer(sim._value_map()["output_updated"])
        assert path[0].op_type == "MaxPool"
        assert path[1].op_type == "Reshape"
        assert path[2].op_type == "QcQuantizeOp"

        sim.qc_quantize_op_dict["relu_output"].enabled = False
        assert sim._get_enabled_quantizer("output") is None
        assert sim._get_path_to_effective_quantizer(sim._value_map()["output_updated"]) is None

    @pytest.mark.parametrize(
        "cast_to",
        [
            onnx.TensorProto.FLOAT,
            onnx.TensorProto.FLOAT16,
            onnx.TensorProto.BFLOAT16,
        ],
    )
    def test_get_enabled_quantizer_propagates_through_float_cast(self, cast_to):
        """
        Effective quantizer should propagate through casts between float types

        input -> Cast(cast_to) -> Cast(float32) -> output
        """
        model = models_for_tests.cast_chain_model(cast_to)
        sim = QuantizationSimModel(model)
        path = sim._get_path_to_effective_quantizer(sim._value_map()["output"])
        assert [node.op_type for node in path] == ["Cast", "Cast", "QcQuantizeOp"]
        assert sim._get_enabled_quantizer("output") is sim.qc_quantize_op_dict["input"]
        assert (
            sim._get_enabled_quantizer("intermediate")
            is sim.qc_quantize_op_dict["input"]
        )

    @pytest.mark.parametrize(
        "elem_type, expected",
        [
            (onnx.TensorProto.FLOAT, np.float32),
            (onnx.TensorProto.FLOAT16, np.float16),
            (onnx.TensorProto.BFLOAT16, ml_dtypes.bfloat16),
            (onnx.TensorProto.INT32, np.int32),
            (onnx.TensorProto.STRING, np.object_),
        ],
    )
    def test_onnx_type_to_np_dtype(self, elem_type, expected):
        """
        Given: An ONNX element type, e.g. a Cast's ``to`` attribute
        When: Map it to a numpy dtype
        Then: BFLOAT16 maps to bfloat16 on every onnx version, not float32 as
              ``onnx.helper.tensor_dtype_to_np_dtype`` gives on onnx < 1.19
        """
        assert aimet_onnx.quantsim._onnx_type_to_np_dtype(elem_type) == np.dtype(
            expected
        )

    def test_get_enabled_quantizer_stops_at_non_float_cast(self):
        """
        Effective quantizer should not propagate through casts to/from non-float types

        input -> Cast(int32) -> Cast(float32) -> output
        """
        model = models_for_tests.cast_chain_model(onnx.TensorProto.INT32)
        sim = QuantizationSimModel(model)

        assert sim.qc_quantize_op_dict["input"].enabled
        assert "intermediate" not in sim.qc_quantize_op_dict
        assert (
            sim._get_enabled_quantizer("output") is not sim.qc_quantize_op_dict["input"]
        )

    @pytest.mark.parametrize(
        "names",
        ["relu_output", ["input", "relu_output"], "output"],
    )
    def test_set_tensor_precision(self, names):
        sim = QuantizationSimModel(models_for_tests.diverse_ops())
        sim.set_tensor_precision(names, aimet_onnx.int16)
        for name in [names] if isinstance(names, str) else names:
            assert sim._get_enabled_quantizer(name).precision() == aimet_onnx.int16

        sim.set_tensor_precision(names, aimet_onnx.float16)
        for name in [names] if isinstance(names, str) else names:
            assert sim._get_enabled_quantizer(name).precision() == aimet_onnx.float16

        sim.set_tensor_precision(names, "int8")
        for name in [names] if isinstance(names, str) else names:
            assert sim._get_enabled_quantizer(name).precision() == aimet_onnx.int8

        # Invalid precision alias raises, does not touch quantizers
        with pytest.raises(ValueError):
            sim.set_tensor_precision(names, "fp11")

        for name in [names] if isinstance(names, str) else names:
            assert sim._get_enabled_quantizer(name).precision() == aimet_onnx.int8

    @pytest.mark.parametrize("name", ["nonexistent", "output"])
    def test_set_tensor_precision_strict(self, name):
        sim = QuantizationSimModel(models_for_tests.diverse_ops())
        for qtzr in sim.qc_quantize_op_dict.values():
            qtzr.enabled = False
        with pytest.raises(ValueError):
            sim.set_tensor_precision(name, aimet_onnx.int16)
        sim.set_tensor_precision(name, aimet_onnx.int16, strict=False)

    @pytest.mark.parametrize("providers", [CPU_PROVIDERS, CUDA_PROVIDERS])
    def test_fp16_model_encodings(self, providers):
        ort.set_seed(1)
        np.random.seed(1)
        if "CUDAExecutionProvider" in providers and not torch.cuda.is_available():
            pytest.skip("Cuda not available")

        fp32_model = models_for_tests.diverse_ops(onnx.TensorProto.FLOAT)
        fp16_model = models_for_tests.diverse_ops(onnx.TensorProto.FLOAT16)

        fp32_dummy_input = make_dummy_input(fp32_model)
        fp16_dummy_input = {
            key: value.astype(np.float16) for key, value in fp32_dummy_input.items()
        }

        fp32_sim = QuantizationSimModel(fp32_model, providers=[providers])
        fp32_sim.compute_encodings([fp32_dummy_input])

        fp16_sim = QuantizationSimModel(fp16_model, providers=[providers])
        fp16_sim.compute_encodings([fp16_dummy_input])

        assert (
            fp32_sim.qc_quantize_op_dict.keys() == fp16_sim.qc_quantize_op_dict.keys()
        )

        fp32_quantizers = list(fp32_sim.qc_quantize_op_dict.values())
        fp16_quantizers = list(fp16_sim.qc_quantize_op_dict.values())

        for i in range(len(fp32_quantizers)):
            assert fp32_quantizers[i].enabled == fp16_quantizers[i].enabled
            if fp32_quantizers[i].enabled and fp16_quantizers[i].enabled:
                fp32_encodings = fp32_quantizers[i].encodings[0]
                fp16_encodings = fp16_quantizers[i].encodings[0]

                fp32_values = [
                    fp32_encodings.min,
                    fp32_encodings.max,
                    fp32_encodings.delta,
                ]
                fp16_values = [
                    fp16_encodings.min,
                    fp16_encodings.max,
                    fp16_encodings.delta,
                ]

                assert np.allclose(fp32_values, fp16_values, atol=0.01)
                assert abs(fp32_encodings.offset - fp16_encodings.offset) <= 1

    @pytest.mark.parametrize("providers", [CPU_PROVIDERS, CUDA_PROVIDERS])
    def test_fp16_model_with_weights_encodings(self, providers):
        if "CUDAExecutionProvider" in providers and not torch.cuda.is_available():
            pytest.skip("Cuda not available")

        fp32_model = models_for_tests.single_residual_model(dtype=torch.float32).model
        fp16_model = models_for_tests.single_residual_model(dtype=torch.float16).model

        fp32_weights_dict = {}
        for weight in fp16_model.graph.initializer:
            np_weight = onnx.numpy_helper.to_array(weight)
            if np_weight.dtype != np.float16:
                continue

            np_weight_fp32 = np_weight.astype(np.float32)
            weight_fp32 = onnx.numpy_helper.from_array(np_weight_fp32, weight.name)
            fp32_weights_dict[weight.name] = weight_fp32

        for i, w in enumerate(fp32_model.graph.initializer):
            if w.name in fp32_weights_dict:
                fp32_model.graph.initializer[i].CopyFrom(fp32_weights_dict[w.name])

        fp32_dummy_input = {"input": np.random.rand(1, 3, 32, 32).astype(np.float32)}
        fp16_dummy_input = {
            key: value.astype(np.float16) for key, value in fp32_dummy_input.items()
        }

        fp32_sim = QuantizationSimModel(fp32_model, providers=providers)
        fp32_sim.compute_encodings([fp32_dummy_input])

        fp16_sim = QuantizationSimModel(fp16_model, providers=providers)
        fp16_sim.compute_encodings([fp16_dummy_input])

        assert (
            fp32_sim.qc_quantize_op_dict.keys() == fp16_sim.qc_quantize_op_dict.keys()
        )

        # Weight tensors of Conv/Gemm/MatMul/ConvTranspose ops in the fp16 sim
        # may legitimately diverge from their fp32 counterparts because stage 4
        # of ``_adjust_weight_scales_against_overflow`` bumps weight_scale to
        # keep ``sx * sw >= fp16.tiny``. Skip tight comparison for those.
        analytic_op_types = ("Conv", "Gemm", "MatMul", "ConvTranspose")
        stage4_weight_names = set()
        for op in fp16_sim.connected_graph.get_all_ops().values():
            if op.type not in analytic_op_types:
                continue
            weight, _ = fp16_sim._get_weight_and_bias(op)
            if weight is not None:
                stage4_weight_names.add(weight.name)

        for name, fp32_qtzr in fp32_sim.qc_quantize_op_dict.items():
            fp16_qtzr = fp16_sim.qc_quantize_op_dict[name]
            assert fp32_qtzr.enabled == fp16_qtzr.enabled
            if not (fp32_qtzr.enabled and fp16_qtzr.enabled):
                continue

            fp32_encodings = fp32_qtzr.encodings[0]
            fp16_encodings = fp16_qtzr.encodings[0]
            fp32_values = [fp32_encodings.min, fp32_encodings.max, fp32_encodings.delta]
            fp16_values = [fp16_encodings.min, fp16_encodings.max, fp16_encodings.delta]

            if name in stage4_weight_names:
                # Stage 4 only bumps up: fp16 weight scale >= fp32 weight scale.
                assert fp16_encodings.delta >= fp32_encodings.delta - 1e-6
            else:
                assert np.allclose(fp32_values, fp16_values, atol=0.01)
                assert abs(fp32_encodings.offset - fp16_encodings.offset) <= 1

    def test_conv_relu_supergroup(self, tmp_dir: str):
        """
        When: Create quantsim with HTP V69 config or lower
        Then:
          - Conv-Relu should NOT be a supergroup
          - Conv output quantizer must be tied with Relu output quantizer
        """
        model = conv_relu()
        sim = QuantizationSimModel(model, config_file="htp_v69")

        conv_input_qtzr = sim.qc_quantize_op_dict["input"]
        conv_output_qtzr = sim.qc_quantize_op_dict["conv_output"]
        relu_output_qtzr = sim.qc_quantize_op_dict["output"]
        assert conv_output_qtzr.enabled
        assert conv_output_qtzr is relu_output_qtzr
        assert conv_input_qtzr is not relu_output_qtzr

        """
        When: Export
        Then: Conv and Relu output encoding should remain identical
        """
        sim.compute_encodings(
            [{"input": np.random.randn(1, 3, 32, 32).astype(np.float32)}]
        )

        sim.export(tmp_dir, "export")
        with open(str(os.path.join(tmp_dir, "export.encodings"))) as f:
            encodings = json.load(f)

        _, conv_out_enc, relu_out_enc = encodings["activation_encodings"]
        conv_out_enc.pop("name")
        relu_out_enc.pop("name")
        assert conv_out_enc == relu_out_enc

        """
        When: Create quantsim with HTP V73 config or higher
        Then:
          - Conv-Relu should be a supergroup
          - Conv input quantizer must NOT be tied with Relu output quantizer
        """
        model = conv_relu()
        sim = QuantizationSimModel(model, config_file="htp_v73")

        conv_input_qtzr = sim.qc_quantize_op_dict["input"]
        conv_output_qtzr = sim.qc_quantize_op_dict["conv_output"]
        relu_output_qtzr = sim.qc_quantize_op_dict["output"]
        assert not conv_output_qtzr.enabled
        assert conv_output_qtzr is not relu_output_qtzr
        assert conv_input_qtzr is not relu_output_qtzr

    def test_conv_relu_multiple_consumers(self):
        """
        Given: model as below

          ... -> conv -> q_out1 --+--> relu ----> q_out2 -> [output_1]
                                  +--> softmax -> q_out3 -> [output_2]

          where q_out2 has fixed encoding constraints [0, ?]
        """

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv2d(3, 3, 3)

            def forward(self, x):
                x = self.conv(x)
                return F.relu(x), F.softmax(x)

        """
        When: _apply_constraints(True) with HTP V69 config
        Then: q_out1 should not be tied with q_out2
        """
        pt_model = Model().eval()
        x = torch.randn(1, 3, 24, 24)
        model = _convert_to_onnx(pt_model, x)
        dummy_input = make_dummy_input(model.model)

        sim = QuantizationSimModel(model, config_file="htp_v69")

        sim.compute_encodings([dummy_input])
        assert not _compare_encodings(
            sim.qc_quantize_op_dict["/conv/Conv_output_0"].encodings[0],
            sim.qc_quantize_op_dict["output"].encodings[0],
        )

    def test_conflicting_shared_weights(self, tmp_path: pathlib.Path):
        """
        Given: LM head model with shared weights as below
        When: Create quantsim
        Then: Raise runtime error, since Gather (embedding) and MatMul (lm_head)
              require separate per-tensor and per-channel param quantizers respectively
        """

        class SharedLMHead(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = torch.nn.Embedding(100, 100)
                self.lm_head = torch.nn.Linear(100, 100, bias=False)
                self.lm_head.weight = self.embedding.weight

            def forward(self, input_ids):
                embeddings = self.embedding(input_ids)
                logits = self.lm_head(embeddings)
                return logits

        torch.onnx.export(
            SharedLMHead(),
            (torch.tensor([[1, 2, 3], [4, 5, 6]]),),
            tmp_path / "shared_lmhead.onnx",
            dynamo=True,
        )
        model = onnx.load(str(tmp_path / "shared_lmhead.onnx"))

        with pytest.raises(
            RuntimeError,
            match=r"Found shared parameter\(s\) with conflicting consumer types",
        ):
            _ = QuantizationSimModel(model)

    def test_shared_bias_analytic_scale(self, tmp_path: pathlib.Path):
        """
        Given: A model whose bias initializer is shared between two Conv nodes
        When: Export int32 bias encodings, which derives analytic bias scales
        Then: Raise RuntimeError, since a shared bias cannot have a single analytic scale
              Duplicating the shared initializer beforehand resolves the conflict.
        """
        model = models_for_tests.conv_model_with_shared_bias(tmp_path)

        sim = QuantizationSimModel(model, quant_scheme=QuantScheme.post_training_tf)
        sim.compute_encodings([make_dummy_input(model)])

        with pytest.raises(RuntimeError):
            sim.export(str(tmp_path), "model", export_int32_bias=True)

        # Does not raise runtime error with export_int32_bias=False
        sim.export(str(tmp_path), "model", export_int32_bias=False)

        # Duplicating the shared bias gives each Conv its own tensor, resolving the conflict.
        duplicate_shared_initializers(model.graph)
        sim = QuantizationSimModel(model, quant_scheme=QuantScheme.post_training_tf)
        sim.compute_encodings([make_dummy_input(model)])
        sim.export(str(tmp_path), "model", export_int32_bias=True)

    def test_connected_graph_reads_sim_tensors_in_loop_body(self):
        """
        Given: A model with a Loop whose body holds two unnamed Constant nodes
        When: A sim is created
        Then: The connected graph reads each Loop-body Constant from the same node of the sim model
        """
        dim = 4
        helper = onnx.helper

        def tensor(name, shape, elem_type=onnx.TensorProto.FLOAT):
            return helper.make_tensor_value_info(name, elem_type, shape)

        def constant(value, output):
            return helper.make_node(
                "Constant",
                [],
                [output],
                value=onnx.numpy_helper.from_array(
                    np.full([dim, dim], value, np.float32)
                ),
            )

        body = helper.make_graph(
            [
                constant(1.0, "k1"),
                constant(2.0, "k2"),
                helper.make_node("Add", ["v_in", "k1"], ["t"], name="body_add1"),
                helper.make_node("Add", ["t", "k2"], ["v_out"], name="body_add2"),
                helper.make_node("Identity", ["c_in"], ["c_out"], name="body_cond"),
            ],
            "body",
            [
                tensor("i", [], onnx.TensorProto.INT64),
                tensor("c_in", [], onnx.TensorProto.BOOL),
                tensor("v_in", [dim, dim]),
            ],
            [tensor("c_out", [], onnx.TensorProto.BOOL), tensor("v_out", [dim, dim])],
        )
        graph = helper.make_graph(
            [
                helper.make_node("Relu", ["x"], ["v0"], name="pre"),
                helper.make_node(
                    "Loop", ["trip", "cond", "v0"], ["vf"], name="loop", body=body
                ),
                helper.make_node("Relu", ["vf"], ["y"], name="post"),
            ],
            "outer",
            [tensor("x", [dim, dim])],
            [tensor("y", [dim, dim])],
            initializer=[
                onnx.numpy_helper.from_array(np.array(2, np.int64), "trip"),
                onnx.numpy_helper.from_array(np.array(True), "cond"),
            ],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
        model.ir_version = 9

        sim = QuantizationSimModel(model)

        def loop_body_constants(ir_model):
            loop = next(node for node in ir_model.graph if node.op_type == "Loop")
            return [
                float(node.attributes["value"].as_tensor().numpy().flat[0])
                for node in loop.attributes["body"].as_graph()
                if node.op_type == "Constant"
            ]

        sim_model = onnx_ir.from_proto(sim.model.model)
        assert loop_body_constants(sim_model) == [1.0, 2.0]
        assert loop_body_constants(sim.connected_graph.model) == [1.0, 2.0]

    @pytest.mark.parametrize(
        "outputs, nodes",
        [
            # Graph input "x" is also a graph output
            (["x", "y"], [("Relu", "x", "y")]),
            # "dangling" is produced but neither consumed nor a graph output
            (["y"], [("Relu", "x", "y"), ("Sigmoid", "x", "dangling")]),
        ],
    )
    def test_quantsim_passthrough_and_dangling_tensors(self, outputs, nodes):
        """
        Given: A model with a pass-through graph input or a dangling node output
        When: A sim is created
        Then: Every activation to quantize gets a quantizer
        """
        helper = onnx.helper

        def tensor(name):
            return helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [1, 4])

        graph = helper.make_graph(
            [
                helper.make_node(op_type, [inp], [out], name=f"{op_type}_{out}")
                for op_type, inp, out in nodes
            ],
            "model",
            [tensor("x")],
            [tensor(name) for name in outputs],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
        model.ir_version = 9

        sim = QuantizationSimModel(model)

        assert set(sim.qc_quantize_op_dict) >= set(sim.activation_names)

    @pytest.mark.parametrize("outer", ["if", "loop"])
    @pytest.mark.parametrize(
        "kind, match",
        [
            ("QcQuantizeOp", "already contains QcQuantizeOp"),
            ("QuantizeLinear", "QuantizeLinear/DequantizeLinear"),
            ("DequantizeLinear", "QuantizeLinear/DequantizeLinear"),
        ],
    )
    def test_quantsim_rejects_quantizers_in_subgraphs(self, outer, kind, match):
        """
        Given: A model whose If or Loop body contains a QcQuantizeOp, QuantizeLinear
               or DequantizeLinear node
        When: A sim is created from the model
        Then: A RuntimeError is raised, as for the same nodes at the top level
        """
        helper = onnx.helper

        def tensor(name, shape=(4,), dtype=onnx.TensorProto.FLOAT):
            return helper.make_tensor_value_info(name, dtype, list(shape))

        if kind == "QcQuantizeOp":
            body_nodes = [
                helper.make_node(
                    "QcQuantizeOp",
                    ["x"],
                    ["bo"],
                    name="q",
                    domain="aimet.customop.cpu",
                )
            ]
        elif kind == "QuantizeLinear":
            body_nodes = [
                helper.make_node("QuantizeLinear", ["x", "s"], ["x_q"], name="q"),
                helper.make_node("Cast", ["x_q"], ["bo"], to=onnx.TensorProto.FLOAT),
            ]
        else:
            body_nodes = [
                helper.make_node("Cast", ["x"], ["x_q"], to=onnx.TensorProto.UINT8),
                helper.make_node("DequantizeLinear", ["x_q", "s"], ["bo"], name="q"),
            ]

        if outer == "if":
            then_branch = helper.make_graph(body_nodes, "then", [], [tensor("bo")])
            else_branch = helper.make_graph(
                [helper.make_node("Neg", ["x"], ["bo"], name="neg")],
                "else",
                [],
                [tensor("bo")],
            )
            if_node = helper.make_node(
                "If",
                ["c"],
                ["y"],
                name="if",
                then_branch=then_branch,
                else_branch=else_branch,
            )
            graph = helper.make_graph(
                [if_node],
                "g",
                [tensor("x"), tensor("c", (), onnx.TensorProto.BOOL)],
                [tensor("y")],
                initializer=[onnx.numpy_helper.from_array(np.array(1.0, np.float32), "s")],
            )
        else:
            body = helper.make_graph(
                [
                    *body_nodes,
                    helper.make_node("Identity", ["cin"], ["cout"], name="idc"),
                ],
                "body",
                [tensor("i", (), onnx.TensorProto.INT64), tensor("cin", (), onnx.TensorProto.BOOL)],
                [tensor("cout", (), onnx.TensorProto.BOOL), tensor("bo")],
            )
            loop_node = helper.make_node(
                "Loop", ["trip", "cond"], ["y"], name="loop", body=body
            )
            graph = helper.make_graph(
                [helper.make_node("Relu", ["x"], ["xr"], name="relu"), loop_node],
                "g",
                [tensor("x")],
                [tensor("y", (None, 4))],
                initializer=[
                    onnx.numpy_helper.from_array(np.array(2, np.int64), "trip"),
                    onnx.numpy_helper.from_array(np.array(True), "cond"),
                    onnx.numpy_helper.from_array(np.array(1.0, np.float32), "s"),
                ],
            )

        model = helper.make_model(
            graph,
            opset_imports=[
                helper.make_opsetid("", 17),
                helper.make_opsetid("aimet.customop.cpu", 1),
            ],
        )
        model.ir_version = 9

        with pytest.raises(RuntimeError, match=match):
            QuantizationSimModel(model)


class TestSessionOptions:
    """Tests for the ``session_options_kwargs`` argument of ``QuantizationSimModel``."""

    def test_default_session_options_is_created_when_none_given(self, tmp_dir):
        model = build_dummy_model()

        sim = QuantizationSimModel(model, path=tmp_dir)

        assert sim._ort_session_options is not None
        assert isinstance(sim._ort_session_options, ort.SessionOptions)

    def test_session_options_kwargs_are_applied(self, tmp_dir):
        model = build_dummy_model()

        sim = QuantizationSimModel(
            model,
            path=tmp_dir,
            session_options_kwargs={
                "intra_op_num_threads": 2,
                "inter_op_num_threads": 1,
            },
        )

        assert sim._ort_session_options.intra_op_num_threads == 2
        assert sim._ort_session_options.inter_op_num_threads == 1

    def test_session_options_kwargs_are_forwarded_to_the_sim_session(self, tmp_dir):
        model = build_dummy_model()

        with patch(
            "aimet_onnx.quantsim.OrtInferenceSession", wraps=OrtInferenceSession
        ) as mock_session_cls:
            sim = QuantizationSimModel(
                model,
                path=tmp_dir,
                session_options_kwargs={"intra_op_num_threads": 3},
            )
            session = sim.session

        assert (
            mock_session_cls.call_args.kwargs["session_options"]
            is sim._ort_session_options
        )
        assert session.get_session_options().intra_op_num_threads == 3

    def test_unknown_session_options_kwarg_raises(self, tmp_dir):
        model = build_dummy_model()

        with pytest.raises(AttributeError):
            QuantizationSimModel(
                model,
                path=tmp_dir,
                session_options_kwargs={"intraop_num_threads_typo": 2},
            )


class TestLowMemoryOrtSessions:
    """Tests for the opt-in ``_low_memory_ort_sessions`` flag."""

    def test_off_by_default(self, tmp_dir):
        sim = QuantizationSimModel(build_dummy_model(), path=tmp_dir)

        assert sim._ort_session_options.enable_mem_pattern is True
        assert sim.providers == ["CPUExecutionProvider"]

    def test_disables_memory_pattern(self, tmp_dir):
        with _low_memory_ort_sessions_enabled():
            sim = QuantizationSimModel(build_dummy_model(), path=tmp_dir)

        assert sim._ort_session_options.enable_mem_pattern is False
        assert sim.session.get_session_options().enable_mem_pattern is False

    def test_flag_is_restored(self, tmp_dir):
        with _low_memory_ort_sessions_enabled():
            pass
        sim = QuantizationSimModel(build_dummy_model(), path=tmp_dir)

        assert sim._ort_session_options.enable_mem_pattern is True

    def test_session_options_kwargs_take_precedence(self, tmp_dir):
        with _low_memory_ort_sessions_enabled():
            sim = QuantizationSimModel(
                build_dummy_model(),
                path=tmp_dir,
                session_options_kwargs={"enable_mem_pattern": True},
            )

        assert sim._ort_session_options.enable_mem_pattern is True

    def test_cpu_providers_unchanged(self, tmp_dir):
        with _low_memory_ort_sessions_enabled():
            sim = QuantizationSimModel(
                build_dummy_model(), path=tmp_dir, providers=["CPUExecutionProvider"]
            )

        assert sim.providers == ["CPUExecutionProvider"]

    @pytest.mark.parametrize(
        "providers, expected",
        [
            (
                ["CUDAExecutionProvider", "CPUExecutionProvider"],
                [
                    (
                        "CUDAExecutionProvider",
                        {"arena_extend_strategy": "kSameAsRequested"},
                    ),
                    "CPUExecutionProvider",
                ],
            ),
            (
                [("CUDAExecutionProvider", {"device_id": 1}), "CPUExecutionProvider"],
                [
                    (
                        "CUDAExecutionProvider",
                        {"arena_extend_strategy": "kSameAsRequested", "device_id": 1},
                    ),
                    "CPUExecutionProvider",
                ],
            ),
            (
                [
                    (
                        "CUDAExecutionProvider",
                        {"arena_extend_strategy": "kNextPowerOfTwo"},
                    )
                ],
                [
                    (
                        "CUDAExecutionProvider",
                        {"arena_extend_strategy": "kNextPowerOfTwo"},
                    )
                ],
            ),
        ],
    )
    def test_cuda_provider_options(self, providers, expected):
        original = copy.deepcopy(providers)

        assert _with_low_memory_cuda_options(providers) == expected
        assert providers == original

    @pytest.mark.cuda
    def test_cuda_session(self, tmp_dir):
        with _low_memory_ort_sessions_enabled():
            sim = QuantizationSimModel(
                build_dummy_model(),
                path=tmp_dir,
                providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
            )

        cuda_options = sim.session.get_provider_options()["CUDAExecutionProvider"]
        assert cuda_options["arena_extend_strategy"] == "kSameAsRequested"
        assert sim.session.get_session_options().enable_mem_pattern is False

        # Sessions rebuilt later keep the same settings
        sim._rebuild_session()
        cuda_options = sim.session.get_provider_options()["CUDAExecutionProvider"]
        assert cuda_options["arena_extend_strategy"] == "kSameAsRequested"


class TestEncodingPropagation:
    def test_output(self):
        """
        Given: model as below

                   +-> q_in1 -> conv1 -> relu1 ---> q_out1 -------v
          [input] -+                                           concat -> q_out3 -> [output]
                   +-> q_in2 -> conv2 -> relu2 ---> q_out2 -------^
        """

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv1 = torch.nn.Conv2d(3, 3, 3)
                self.relu1 = torch.nn.ReLU()
                self.conv2 = torch.nn.Conv2d(3, 3, 3)
                self.relu2 = torch.nn.ReLU()

            def forward(self, x):
                x1 = x2 = x
                x1 = self.conv1(x1)
                x1 = self.relu1(x1)
                x2 = self.conv2(x2)
                x2 = self.relu2(x2)
                return torch.cat([x1, x2])

        """
       When: _apply_constraints(True)

       Then: q_out1 and q_out2 are replaced with q_out3 as below

                  +-> q_in1 -> conv1 -> relu1 -> **q_out3** -----v
         [input] -+                                           concat -> q_out3- > [output]
                  +-> q_in2 -> conv2 -> relu2 -> **q_out3** -----^
        """
        pt_model = Model().eval()
        x = torch.randn(1, 3, 24, 24)
        model = _convert_to_onnx(pt_model, x)
        dummy_input = make_dummy_input(model.model)
        sim = QuantizationSimModel(model)

        sim.compute_encodings([dummy_input])
        assert _compare_encodings(
            sim.qc_quantize_op_dict["/relu1/Relu_output_0"].encodings[0],
            sim.qc_quantize_op_dict["output"].encodings[0],
        )
        assert _compare_encodings(
            sim.qc_quantize_op_dict["/relu2/Relu_output_0"].encodings[0],
            sim.qc_quantize_op_dict["output"].encodings[0],
        )

    def test_math_invariant(self):
        """
        Given: model as below

                         +--> conv1 ---> relu1 -----> q3 -------------v
          [input] -> q1 -+                                           concat -> q4 -> [output]
                         +--> Mul ---> q2 ---> transpose -> permute --^
        """

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv1 = torch.nn.Conv2d(3, 3, 3, padding=1)
                self.relu1 = torch.nn.ReLU()

            def forward(self, x):
                x1 = x
                x2 = x * 2
                x1 = self.conv1(x1)
                x1 = self.relu1(x1)
                x2 = torch.reshape(x2, (-1, 24, 24, 3))
                x2 = torch.permute(x2, (0, 3, 1, 2))
                return torch.cat([x1, x2])

        """
        When: _apply_constraints(True)

        Then:
                         +--> conv1 ---> relu1 -----> **q4**- --------v
          [input] -> q1 -+                                           concat -> q4 -> [output]
                         +--> Mul -> **q4** -> transpose -> permute --^
        """
        pt_model = Model().eval()
        dummy_input = torch.randn(1, 3, 24, 24)
        model = _convert_to_onnx(pt_model, dummy_input)
        dummy_input = make_dummy_input(model.model)
        sim = QuantizationSimModel(model)
        sim.compute_encodings([dummy_input])

        assert (
            sim.qc_quantize_op_dict["/relu1/Relu_output_0"]
            == sim.qc_quantize_op_dict["/Mul_output_0"]
            == sim.qc_quantize_op_dict["output"]
        )
        assert sim.qc_quantize_op_dict["input"] is not sim.qc_quantize_op_dict["output"]

    def test_concat_tree(self, tmp_path: pathlib.Path):
        """
        Given: model as below

                    +-> q_in1a -> conv1a -> q_out1a -> concat1 -> q_out1c -> reshape --+
                    +-> q_in1b -> conv1b -> q_out1b ------^                            v
          [input] --+                                                               concat3 -> q_out3 -> [output]
                    +-> q_in2a -> conv2a -> q_out2a -> concat2 -> q_out2c -------------^
                    +-> q_in2b -> conv2b -> q_out2b ------^
        """

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv1a = torch.nn.Conv2d(3, 3, 3)
                self.conv1b = torch.nn.Conv2d(3, 3, 3)
                self.conv2a = torch.nn.Conv2d(3, 3, 3)
                self.conv2b = torch.nn.Conv2d(3, 3, 3)

            def forward(self, x):
                x1a = x1b = x2a = x2b = x
                x1a = self.conv1a(x1a)
                x1b = self.conv1b(x1b)
                x1 = torch.cat([x1a, x1b])
                x1 = torch.reshape(x1, (-1, 22, 22, 3))
                x1 = torch.permute(x1, (0, 3, 1, 2))
                x2a = self.conv2a(x2a)
                x2b = self.conv2b(x2b)
                x2 = torch.cat([x2a, x2b])
                return torch.cat([x1, x2])

        pt_model = Model().eval()
        dummy_input = torch.randn(1, 3, 24, 24)
        model = _convert_to_onnx(pt_model, dummy_input)
        dummy_input = make_dummy_input(model.model)
        """
        When: _apply_constraints(True)

        Then: All q_out{*} are replaced with q_out3 as below

                    +-> q_in1a -> conv1a -> *q_out3* -> concat1 -> *q_out3* -> reshape --+
                    +-> q_in1b -> conv1b -> *q_out3* ------^                             v
          [input] --+                                                                 concat3 -> q_out3 -> [output]
                    +-> q_in2a -> conv2a -> *q_out3* -> concat2 -> *q_out3* -------------^
                    +-> q_in2b -> conv2b -> *q_out3* ------^
        """
        sim = QuantizationSimModel(model)
        sim.compute_encodings([dummy_input])

        for cg_op in sim.connected_graph.ordered_ops:
            if cg_op.type in ["Conv", "Concat"]:
                _, out_qtzr, __ = sim.get_op_quantizers(cg_op)
                assert _compare_encodings(
                    out_qtzr[0].encodings[0],
                    sim.qc_quantize_op_dict["output"].encodings[0],
                )
        """
        Given:
            x ---> Sigmoid -------+
            y ---> Sigmoid -------+-> Concat -> Transpose -------+
            z -+-> Sigmoid -------+                              |
               +-------------------------------------------------+-> Concat ------->

        When: Create quantsim with HTP config file
        Then:
            x -> q1 ---> Sigmoid -> q4 -+
            y -> q2 ---> Sigmoid -> q5 -+-> Concat -> q7 -> Transpose -+
            z -> q3 -+-> Sigmoid -> q6 -+                              |
                     +-------------------------------------------------+-> Concat -> q7 ->
        """

        class Model(torch.nn.Module):
            def forward(self, x, y, z):
                out = torch.cat(
                    (
                        torch.nn.functional.sigmoid(x),
                        torch.nn.functional.sigmoid(y),
                        torch.nn.functional.sigmoid(z),
                    )
                )
                return torch.cat((z, out.transpose(0, 1)), dim=1)

        model = Model()
        inputs = (torch.randn(10, 10), torch.randn(10, 10), torch.randn(10, 10))
        torch.onnx.export(
            model,
            inputs,
            tmp_path / "concat_tree.onnx",
            input_names=["x", "y", "z"],
            output_names=["output"],
            dynamo=False,
        )

        sim = aimet_onnx.QuantizationSimModel(
            onnx.load(tmp_path / "concat_tree.onnx"), config_file="htp_v81"
        )

        assert (
            sim.qc_quantize_op_dict["/Concat_output_0"]
            is sim.qc_quantize_op_dict["output"]
        )

        assert (
            sim.qc_quantize_op_dict["z"]._encoding_min_max_fixed_vals
            == sim.qc_quantize_op_dict["/Concat_output_0"]._encoding_min_max_fixed_vals
            == sim.qc_quantize_op_dict["output"]._encoding_min_max_fixed_vals
            == None
        )

        assert (
            sim.qc_quantize_op_dict["/Sigmoid_output_0"]
            is not sim.qc_quantize_op_dict["output"]
        )
        assert (
            sim.qc_quantize_op_dict["/Sigmoid_1_output_0"]
            is not sim.qc_quantize_op_dict["output"]
        )
        assert (
            sim.qc_quantize_op_dict["/Sigmoid_2_output_0"]
            is not sim.qc_quantize_op_dict["output"]
        )

        assert (
            sim.qc_quantize_op_dict["/Sigmoid_output_0"]._encoding_min_max_fixed_vals
            == sim.qc_quantize_op_dict[
                "/Sigmoid_1_output_0"
            ]._encoding_min_max_fixed_vals
            == sim.qc_quantize_op_dict[
                "/Sigmoid_2_output_0"
            ]._encoding_min_max_fixed_vals
            == (0.0, 1.0)
        )

    @pytest.mark.parametrize("bitwidth", [8, 16])
    def test_encoding_constraints(self, bitwidth: int):
        """
        Given: model as below

        [input] -> Sigmoid -> MaxPool -> Softmax -> Resize -> Reshape -+
                                                                       V
                                                              ... -> MatMul -> [output]
        """

        class Model(torch.nn.Module):
            def forward(self, x: torch.Tensor):
                x = torch.nn.functional.sigmoid(x)
                x = torch.nn.functional.avg_pool2d(x, (3, 3))
                x *= 100
                x = torch.nn.functional.softmax(x)
                x = torch.nn.functional.interpolate(x, size=(50, 50), mode="bilinear")
                return torch.ones(50, 50) @ x.reshape(50, 150)

        """
        When: _apply_constraints(True)
        Then:
          1. Sigmoid output encoding should be fixed to [0, 1]
          2. Sigmoid output quantizer and MaxPool output quantizer should be identical
          3. Softmax output encoding should be symmetric and fixed to [-1, 1]
          4. Softmax output quantizer and Resize output quantizer should be identical
        """
        pt_model = Model().eval()
        dummy_input = torch.randn(1, 3, 224, 224)
        model = _convert_to_onnx(pt_model, dummy_input)
        dummy_input = make_dummy_input(model.model)
        sim = QuantizationSimModel(
            model,
            activation_type=aimet_onnx.int8 if bitwidth == 8 else aimet_onnx.int16,
            config_file="htp_v81",
        )
        sim.compute_encodings([dummy_input])

        assert (
            sim.qc_quantize_op_dict["/Sigmoid_output_0"]
            is sim.qc_quantize_op_dict["/AveragePool_output_0"]
        )
        (output_encoding,) = sim.qc_quantize_op_dict[
            "/Sigmoid_output_0"
        ].get_encodings()
        expected_scale = 1 / (2**bitwidth - 1)
        assert output_encoding.min == 0
        assert output_encoding.max == 1
        assert output_encoding.offset == 0
        assert np.allclose(
            output_encoding.delta, expected_scale, atol=np.finfo(np.float32).eps
        )

        assert (
            sim.qc_quantize_op_dict["/Softmax_output_0"]
            is sim.qc_quantize_op_dict["/Resize_output_0"]
        )
        (output_encoding,) = sim.qc_quantize_op_dict[
            "/Softmax_output_0"
        ].get_encodings()
        expected_scale = 1 / (2 ** (bitwidth - 1) - 1)
        assert np.allclose(output_encoding.min, -1, atol=expected_scale)
        assert output_encoding.max == 1
        assert output_encoding.offset == -(2 ** (bitwidth - 1))
        assert np.allclose(
            output_encoding.delta, expected_scale, atol=np.finfo(np.float32).eps
        )

    def test_encoding_constraints2(self):
        """
        Given: model as below

        [input] -> Conv -> Reshape -> Resize -> [output]
        """

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv2d(3, 3, 3)

            def forward(self, x: torch.Tensor):
                x = self.conv(x)
                x = x.reshape(9, 1, 222, 222)
                return torch.nn.functional.interpolate(
                    x, size=(50, 50), mode="bilinear"
                )

        """
        When: _apply_constraints(True)
        Then: Resize output encoding should inherit Conv output encoding (not Reshape)
        """
        pt_model = Model().eval()
        dummy_input = torch.randn(3, 3, 224, 224)
        model = _convert_to_onnx(pt_model, dummy_input)
        dummy_input = make_dummy_input(model.model)
        sim = QuantizationSimModel(model, config_file="htp_v81")
        sim.compute_encodings([dummy_input])

        assert (
            sim.qc_quantize_op_dict["/conv/Conv_output_0"]
            is sim.qc_quantize_op_dict["output"]
        )

    def test_encoding_constraints3(self):
        """
        Given: model as below

        [input] -+-> Sigmoid -> Concat -> [output]
                 +-> Softmax ----^
        """

        class Model(torch.nn.Module):
            def forward(self, x: torch.Tensor):
                return torch.cat(
                    (
                        torch.sigmoid(x),
                        torch.nn.functional.softmax(x),
                    )
                )

        """
        When: _apply_constraints(True)
        Then: Concat output quantizers should be fixed to range [0, 1]
        """
        pt_model = Model().eval()
        dummy_input = torch.randn(1, 3, 224, 224)
        model = _convert_to_onnx(pt_model, dummy_input)
        dummy_input = make_dummy_input(model.model)
        sim = QuantizationSimModel(model, config_file="htp_v81")
        sim.compute_encodings([dummy_input])

        assert (
            sim.qc_quantize_op_dict["/Sigmoid_output_0"]
            is sim.qc_quantize_op_dict["/Softmax_output_0"]
        )
        assert (
            sim.qc_quantize_op_dict["/Softmax_output_0"]
            is sim.qc_quantize_op_dict["output"]
        )
        (output_encoding,) = sim.qc_quantize_op_dict["output"].get_encodings()
        expected_scale = 1 / 255
        assert output_encoding.min == 0
        assert output_encoding.max == 1
        assert output_encoding.offset == 0
        assert np.allclose(
            output_encoding.delta, expected_scale, atol=np.finfo(np.float32).eps
        )

        """
        Given: model as below

        [input] -+-> Sigmoid -> Concat -> [output]
                 +-> MatMul -----^
        """

        class Model(torch.nn.Module):
            def forward(self, x: torch.Tensor):
                return torch.cat(
                    (
                        torch.sigmoid(x),
                        x @ x,
                    )
                )

        """
        When: _apply_constraints(True)
        Then: Only MatMul output quantizer must be tied with Concat output quantizer
        """
        pt_model = Model().eval()
        dummy_input = torch.randn(100, 100)
        model = _convert_to_onnx(pt_model, dummy_input)
        dummy_input = make_dummy_input(model.model)
        sim = QuantizationSimModel(model, config_file="htp_v81")
        sim.compute_encodings([dummy_input])

        assert (
            sim.qc_quantize_op_dict["/Sigmoid_output_0"]
            is not sim.qc_quantize_op_dict["output"]
        )
        assert (
            sim.qc_quantize_op_dict["/MatMul_output_0"]
            is sim.qc_quantize_op_dict["output"]
        )

        (sigmoid_output_encoding,) = sim.qc_quantize_op_dict[
            "/Sigmoid_output_0"
        ].get_encodings()
        expected_scale = 1 / 255
        assert sigmoid_output_encoding.min == 0
        assert sigmoid_output_encoding.max == 1
        assert sigmoid_output_encoding.offset == 0
        assert np.allclose(
            sigmoid_output_encoding.delta, expected_scale, atol=np.finfo(np.float32).eps
        )

    def test_concat_unquantized_input_is_unconstrained(self):
        """
        Given: model as below

        [input] ----------> Relu ---> Concat -> [output]
        [int_input] -> Cast(to=float) -----^

        Cast output has no quantizer, since its input is an integer
        """
        model = onnx.helper.make_model(
            onnx.helper.make_graph(
                [
                    onnx.helper.make_node("Relu", ["input"], ["relu"]),
                    onnx.helper.make_node(
                        "Cast", ["int_input"], ["cast"], to=onnx.TensorProto.FLOAT
                    ),
                    onnx.helper.make_node(
                        "Concat", ["relu", "cast"], ["output"], axis=0
                    ),
                ],
                "relu_cast_concat",
                [
                    onnx.helper.make_tensor_value_info(
                        "input", onnx.TensorProto.FLOAT, [4]
                    ),
                    onnx.helper.make_tensor_value_info(
                        "int_input", onnx.TensorProto.INT64, [4]
                    ),
                ],
                [
                    onnx.helper.make_tensor_value_info(
                        "output", onnx.TensorProto.FLOAT, [8]
                    )
                ],
            ),
            opset_imports=[onnx.helper.make_opsetid("", 17)],
        )
        model.ir_version = 10

        """
        When: _apply_constraints(True)
        Then: Concat output must not inherit Relu's [0, ?] range,
              since Cast output is unconstrained and can be negative
        """
        sim = QuantizationSimModel(model, config_file="htp_v81")
        assert sim.qc_quantize_op_dict["relu"]._encoding_min_max_fixed_vals == (
            0.0,
            None,
        )
        assert sim.qc_quantize_op_dict["output"]._encoding_min_max_fixed_vals is None
        assert sim.qc_quantize_op_dict["output"] is not sim.qc_quantize_op_dict["relu"]

        inputs = {
            "input": np.array([-1, 0, 0.5, 1], dtype=np.float32),
            "int_input": np.array([-2, -1, 0, 1], dtype=np.int64),
        }
        sim.compute_encodings([inputs])
        (out,) = sim.session.run(None, inputs)
        (output_encoding,) = sim.qc_quantize_op_dict["output"].get_encodings()
        assert np.allclose(out[4:], [-2, -1, 0, 1], atol=output_encoding.delta)

    def test_quantsim_skips_unsafe_concat_tie_quantizers(self):
        """
        Given the model:

                        ----- Add -------------
                -- Add -+------------+
        Input --+                    Concat ---
                -- Relu -- MaxPool --+

        Relu output quantizer has different constraints from Add, so concat tying should be skipped
        """
        model = models_for_tests.relu_maxpool_concat_model()
        with _apply_constraints(True):
            sim = QuantizationSimModel(model, config_file="htp_v79")

        assert sim.qc_quantize_op_dict["relu_output"]._encoding_min_max_fixed_vals == (
            0.0,
            None,
        )
        assert (
            sim.qc_quantize_op_dict["concat_output"]._encoding_min_max_fixed_vals
            is None
        )
        assert (
            sim.qc_quantize_op_dict["concat_output"]
            is not sim.qc_quantize_op_dict["relu_output"]
        )

    def test_propagation_retains_relu_constraints(self):
        """
        Given the model:

        [input] -> Relu -> [output]

        Relu input and output quantizers have matching encoding constraints of (0.0, None)
        """
        model = models_for_tests.simple_relu_model()
        with _apply_constraints(True):
            sim = QuantizationSimModel(model, config_file="htp_v79")

        assert sim.qc_quantize_op_dict["output"]._encoding_min_max_fixed_vals == (
            0.0,
            None,
        )
        assert sim.qc_quantize_op_dict["input"]._encoding_min_max_fixed_vals == (
            0.0,
            None,
        )

    def test_quantsim_skips_unsafe_concat_tie_quantizers_2(self):
        """
        Given the pattern:

                -- Add -+-----------+
        Input --+                   Concat ---
                -- Mul -- MaxPool --+
                                    -- Add ---

        Mul output quantizer is consumed by both Concat and Add, so Concat tying should not occur
        """
        model = models_for_tests.unsafe_concat_tie_model()
        with _apply_constraints(True):
            sim = QuantizationSimModel(model, config_file="htp_v79")

        assert (
            sim.qc_quantize_op_dict["concat_output"]
            is not sim.qc_quantize_op_dict["mul_output"]
        )

    def test_quantsim_skips_unsafe_split_relu_tie_quantizers(self):
        """
        Given
                                      +-----------------------> (output_2)
        (input) -> input_QDQ -> Split +-> Relu -> output_QDQ -> (output_1)
                                                  (∈ [0, ?])

        output_QDQ should NOT be tied to input_QDQ
        """
        model = models_for_tests.unsafe_split_relu_tie_model()
        with _apply_constraints(True):
            sim = QuantizationSimModel(model, config_file="htp_v79")

        # No quantizer should be tied
        assert len(sim.qc_quantize_op_dict.keys()) == len(
            set(sim.qc_quantize_op_dict.values())
        )

    def test_quantsim_skips_unsafe_split_concat_tie_quantizers(self):
        """
        Given
                                          +-------------------------> (output_2)
        (input_1) -> input_1_QDQ -> Split +-> Concat -> output_QDQ -> (output_1)
        (input_2) -> input_2_QDQ ---------------^

        output_QDQ should be tied to input_2_QDQ, but NOT to input_1_QDQ
        """
        model = models_for_tests.unsafe_split_concat_tie_model()
        with _apply_constraints(True):
            sim = QuantizationSimModel(model, config_file="htp_v79")

        assert sim.qc_quantize_op_dict.keys() == {"input_1", "input_2", "output_1"}
        assert sim.qc_quantize_op_dict["output_1"] is sim.qc_quantize_op_dict["input_2"]
        assert (
            sim.qc_quantize_op_dict["output_1"]
            is not sim.qc_quantize_op_dict["input_1"]
        )

    @pytest.mark.parametrize(
        "model_factory",
        [
            lambda: models_for_tests.simple_scatter_model(use_scatter_nd=False),
            lambda: models_for_tests.simple_scatter_model(use_scatter_nd=True),
            lambda: models_for_tests.scatter_with_shared_input_model(
                use_scatter_nd=False
            ),
            lambda: models_for_tests.scatter_with_shared_input_model(
                use_scatter_nd=True
            ),
        ],
        ids=[
            "simple_scatter_elements",
            "simple_scatter_nd",
            "shared_input_scatter_elements",
            "shared_input_scatter_nd",
        ],
    )
    def test_scatter_ties_data_and_updates_to_output(self, model_factory):
        """
        For ScatterElements/ScatterND, input[0] (data) and input[2] (updates)
        quantizers should both be tied to output[0] quantizer.
        """
        model = model_factory()
        sim = QuantizationSimModel(model, config_file="htp_v79")

        scatter_op = next(
            op
            for op in sim.connected_graph.ordered_ops
            if op.type in ("ScatterElements", "ScatterND")
        )
        output_qtzr = sim._get_enabled_quantizer(scatter_op.outputs[0].name)
        data_qtzr = sim._get_enabled_quantizer(scatter_op.inputs[0].name)
        updates_qtzr = sim._get_enabled_quantizer(scatter_op.inputs[2].name)

        assert data_qtzr is output_qtzr
        assert updates_qtzr is output_qtzr

    @pytest.mark.parametrize(
        "model_factory",
        [
            lambda: models_for_tests.scatter_with_relu_data_model(use_scatter_nd=False),
            lambda: models_for_tests.scatter_with_relu_data_model(use_scatter_nd=True),
        ],
        ids=[
            "relu_data_scatter_elements",
            "relu_data_scatter_nd",
        ],
    )
    def test_scatter_skips_tie_when_input_has_encoding_constraint(self, model_factory):
        """
        Relu output (data) has encoding constraint [0, None].
        Input (updates) has multiple consumers (Relu and Scatter).
        Neither data nor updates quantizer should be tied to scatter output.
        """
        model = model_factory()
        sim = QuantizationSimModel(model, config_file="htp_v79")

        scatter_op = next(
            op
            for op in sim.connected_graph.ordered_ops
            if op.type in ("ScatterElements", "ScatterND")
        )
        output_qtzr = sim._get_enabled_quantizer(scatter_op.outputs[0].name)
        data_qtzr = sim._get_enabled_quantizer(scatter_op.inputs[0].name)
        updates_qtzr = sim._get_enabled_quantizer(scatter_op.inputs[2].name)

        assert data_qtzr is not output_qtzr
        assert updates_qtzr is not output_qtzr

    def test_partial_encoding_constraints(self):
        """
        Given: model as below

        [input] --> Conv -> Relu -> [output]
        """
        pt_model = torch.nn.Sequential(
            torch.nn.Conv2d(3, 3, 3),
            torch.nn.ReLU(),
        ).eval()
        dummy_input = torch.randn(1, 3, 224, 224)
        model = _convert_to_onnx(pt_model, dummy_input)

        """
        When: Create quantsim with HTP config file
        Then: Relu output quantizers should be fixed to range [0, ?]
        """
        dummy_input = make_dummy_input(model.model)
        sim = QuantizationSimModel(model, config_file="htp_v81")

        output_qtzr = sim.qc_quantize_op_dict["output"]
        assert output_qtzr._encoding_min_max_fixed_vals == (0.0, None)

        sim.compute_encodings([dummy_input])

        (output_encoding,) = output_qtzr.get_encodings()
        assert output_encoding.min == 0

        (output,) = sim.session.run(None, dummy_input)
        assert np.all(output >= 0)

    @pytest.mark.parametrize(
        "op_type_under_test",
        [torch.nn.AvgPool2d, torch.nn.Upsample],
    )
    @pytest.mark.skip_on_windows_arm64("onnxsim is not available on Windows ARM64")
    def test_output_parametrized(self, op_type_under_test):
        """
        Given: model as below
           [input] -+-> q_in1 -> conv1 -> q_out1 -> op_type_under_test -> q_out2 -> [output]
        """
        from onnxsim import simplify

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv1 = torch.nn.Conv2d(3, 3, 3)
                self.op_type_under_test = op_type_under_test(3)

            def forward(self, x):
                x1 = self.conv1(x)
                return self.op_type_under_test(x1)

        """
       When: _apply_constraints(True)

       Then: q_out1 will be replaced with q_out2 as below

             [input] -+-> q_in1 -> conv1 -> *q_out2* -> op_type_under_test -> q_out2 -> [output]

        """
        pt_model = Model().eval()
        x = torch.randn(1, 3, 24, 24)
        model = _convert_to_onnx(pt_model, x)
        # simplifier required to transform torch.nn.Upsample into a single onnx Resize op
        model.model, _ = simplify(model.model)
        dummy_input = make_dummy_input(model.model)
        sim = QuantizationSimModel(model)
        sim.compute_encodings([dummy_input])

        for cg_op in sim.connected_graph.ordered_ops:
            if cg_op.type in ["Conv"]:
                _, out_qtzr, __ = sim.get_op_quantizers(cg_op)
                if out_qtzr:
                    assert _compare_encodings(
                        out_qtzr[0].encodings[0],
                        sim.qc_quantize_op_dict["output"].encodings[0],
                    )

    def test_resize_concat(self, tmp_path: pathlib.Path):
        """
        Given:
            [input1] -------> Resize -> q1 -+
                                            |-> Concat ------> [output]
            [input2] -----------------------+

        When: Create quantsim with tie_encodings=True
        Then:
            [input1] -> q1 -> Resize -> q1 -+
                                            |-> Concat -> q2 -> [output]
            [input2] -> q2 -----------------+
        """

        class Model(torch.nn.Module):
            def forward(self, x, y):
                x = torch.nn.functional.interpolate(x, size=(50, 50), mode="bilinear")
                return torch.cat((x, y), dim=1)

        model = Model()
        inputs = (torch.randn(1, 3, 24, 24), torch.randn(1, 3, 50, 50))

        torch.onnx.export(
            model,
            inputs,
            tmp_path / "resize_concat.onnx",
            input_names=["input_1", "input_2"],
            output_names=["output"],
            dynamo=False,
        )
        onnx_model = onnx.load(tmp_path / "resize_concat.onnx")

        sim = QuantizationSimModel(onnx_model, config_file="htp_v81")
        sim.compute_encodings([make_dummy_input(onnx_model)])

        assert (
            sim.qc_quantize_op_dict["/Resize_output_0"]
            is sim.qc_quantize_op_dict["input_1"]
        )
        assert sim.qc_quantize_op_dict["output"] is sim.qc_quantize_op_dict["input_2"]
        assert (
            sim.qc_quantize_op_dict["output"]
            is not sim.qc_quantize_op_dict["/Resize_output_0"]
        )

        """
        Given:
                           +---> Conv -------+
            [input] -------|                 |-> Concat -------> [output]
                           +-> Resize -------+

        When: Create quantsim with tie_encodings=True
        Then:
                           +---> Conv -> q4 -+
            [input] -> q1 -|                 |-> Concat -> q4 -> [output]
                           +-> Resize -> q1 -+
        """

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv2d(3, 3, 3)

            def forward(self, input):
                x1 = self.conv(input)
                x2 = torch.nn.functional.interpolate(
                    input, size=(x1.shape[2], x1.shape[3]), mode="bilinear"
                )
                return torch.cat((x1, x2), dim=1)

        model = Model()
        inputs = (torch.randn(1, 3, 24, 24),)
        torch.onnx.export(
            model,
            inputs,
            tmp_path / "conv_resize_concat.onnx",
            input_names=["input"],
            output_names=["output"],
            dynamo=False,
        )
        onnx_model = onnx.load(tmp_path / "conv_resize_concat.onnx")

        sim = QuantizationSimModel(onnx_model, config_file="htp_v81")
        sim.compute_encodings([make_dummy_input(onnx_model)])

        assert (
            sim.qc_quantize_op_dict["/Resize_output_0"]
            is sim.qc_quantize_op_dict["input"]
        )
        assert (
            sim.qc_quantize_op_dict["/conv/Conv_output_0"]
            is sim.qc_quantize_op_dict["output"]
        )
        assert (
            sim.qc_quantize_op_dict["output"]
            is not sim.qc_quantize_op_dict["/Resize_output_0"]
        )
        """
        Given:
            [x] ------------------+
                                  |-> Concat --------> [out1]
                       +----------+
                       |
            [y] -------+-> Resize -------+
                                         |-> Concat -> [out2]
            [z] -------------------------+

        When: Create quantsim with tie_encodings=True
        Then:
            [x] -> q1 ------------+
                                  |-> Concat -> q1 -> [out1]
                       +----------+
                       |
            [y] -> q2 -+-> Resize -> q2 -+
                                         |-> Concat -> q3 -> [out2]
            [z] -> q3 -------------------+
        """

        class Model(torch.nn.Module):
            def forward(self, x, y, z):
                out1 = torch.cat([x, y], dim=1)
                y_resized = torch.nn.functional.interpolate(
                    y, size=(64, 64), mode="nearest"
                )
                out2 = torch.cat([y_resized, z], dim=1)
                return out1, out2

        model = Model()
        dummy_input = (
            torch.randn(1, 3, 32, 32),
            torch.randn(1, 3, 32, 32),
            torch.randn(1, 3, 64, 64),
        )
        torch.onnx.export(
            model,
            dummy_input,
            tmp_path / "concat_resize.onnx",
            input_names=["x", "y", "z"],
            output_names=["out1", "out2"],
            dynamo=False,
        )

        sim = aimet_onnx.QuantizationSimModel(
            onnx.load(tmp_path / "concat_resize.onnx")
        )

        sim.compute_encodings(
            [
                {
                    "x": dummy_input[0].numpy(),
                    "y": dummy_input[1].numpy(),
                    "z": dummy_input[2].numpy(),
                }
            ]
        )

        assert sim.qc_quantize_op_dict["x"] is sim.qc_quantize_op_dict["out1"]
        assert (
            sim.qc_quantize_op_dict["y"] is sim.qc_quantize_op_dict["/Resize_output_0"]
        )
        assert sim.qc_quantize_op_dict["y"] is not sim.qc_quantize_op_dict["out2"]
        assert sim.qc_quantize_op_dict["z"] is sim.qc_quantize_op_dict["out2"]

    def test_integer_concat(self):
        """
        When: Model contains unquantizable layers with op_type in quantsim.op_types_to_tie_qtzrs
        Then: Error should not be thrown during quantsim init
        """
        model = models_for_tests.integer_concat_model()
        with _apply_constraints(True):
            sim = QuantizationSimModel(model)

        with pytest.raises(ValueError):
            sim.set_quantizers({"out_shape": sim.qc_quantize_op_dict["model_input"]})

    def test_gather_concat(self):
        model = models_for_tests.gather_concat_model()
        sim = QuantizationSimModel(model)

        sim.compute_encodings([make_dummy_input(model)])
        concat_out_scale = sim.qc_quantize_op_dict["out"].get_encodings()[0].delta

        # Encoding should propagate through the 'x' input of Gather
        assert (
            sim.qc_quantize_op_dict["x_2"].get_encodings()[0].delta == concat_out_scale
        )
        # Encoding should not propagate through the 'indices' input of Gather
        assert (
            not sim.qc_quantize_op_dict["z"].get_encodings()[0].delta
            == concat_out_scale
        )
        # Encoding should not propagate through Mul
        assert (
            not sim.qc_quantize_op_dict["x"].get_encodings()[0].delta
            == concat_out_scale
        )

    def test_set_quantizers(self):
        model = models_for_tests.gather_concat_model()
        sim = QuantizationSimModel(model)

        assert sim.qc_quantize_op_dict["x"] is not sim.qc_quantize_op_dict["out"]
        assert sim.qc_quantize_op_dict["y"] is not sim.qc_quantize_op_dict["out"]

        """
        When: Tie quantizers for two tensors together
        Then: sim.qc_quantize_op_dict points to the same object for both tensors
        """
        quantizer = sim.qc_quantize_op_dict["out"]
        sim.set_quantizers({"x": quantizer, "y": quantizer})

        assert sim.qc_quantize_op_dict["x"] is sim.qc_quantize_op_dict["out"]
        assert sim.qc_quantize_op_dict["y"] is sim.qc_quantize_op_dict["out"]

        """
        When: An tensor name passed to sim.set_quantizers does not exist in sim.qc_quantize_op_dict
        Then: raise ValueError
        """
        with pytest.raises(ValueError):
            sim.set_quantizers({"z_int": quantizer})
        with pytest.raises(ValueError):
            sim.set_quantizers({"x_updated": quantizer})

        """
        When: quantizer is not of type QcQuantizeOp
        Then: raise TypeError
        """
        with pytest.raises(TypeError):
            sim.set_quantizers({"out": "x"})

        quantizer.set_bitwidth(4)
        sim.compute_encodings([make_dummy_input(model)])

        out_delta = sim.qc_quantize_op_dict["out"].get_encodings()[0].delta
        assert sim.qc_quantize_op_dict["x"].get_encodings()[0].delta == out_delta
        assert sim.qc_quantize_op_dict["y"].get_encodings()[0].delta == out_delta

    def test_session_is_built_on_first_use(self):
        """
        Given: A sim (an ORT session build takes minutes for large models, and the sim's
               quantizers are usually tied before its session is first run)
        """
        model = models_for_tests.gather_concat_model()
        dummy_input = make_dummy_input(model)
        with patch(
            "aimet_onnx.quantsim.OrtInferenceSession", wraps=OrtInferenceSession
        ) as session_cls:
            sim = QuantizationSimModel(model)

            """
            When: Its quantizers are tied, twice
            Then: No session is built
            """
            quantizer = sim.qc_quantize_op_dict["out"]
            sim.set_quantizers({"x": quantizer})
            sim.set_quantizers({"y": quantizer})
            assert session_cls.call_count == 0

            """
            When: The session is used
            Then: It is built once, and runs the tied quantizer
            """
            quantizer.set_bitwidth(4)
            sim.compute_encodings([dummy_input])
            sim.session.run(None, dummy_input)
            assert session_cls.call_count == 1
            assert sim.qc_quantize_op_dict["x"].get_encodings()[0].delta == (
                quantizer.get_encodings()[0].delta
            )

            """
            When: A quantizer is untied after the session is built
            Then: The next use builds a new session, which runs the untied quantizer
            """
            untied = quantizer._copy()
            untied.set_bitwidth(8)
            sim.set_quantizers({"x": untied})
            sim.compute_encodings([dummy_input])
            assert session_cls.call_count == 2
            assert untied.get_encodings()[0].delta != quantizer.get_encodings()[0].delta

            """
            When: The session is dropped
            Then: It stays dropped until it is rebuilt explicitly
            """
            del sim.session
            assert sim.session is None
            sim._rebuild_session()
            assert sim.session is not None
            assert session_cls.call_count == 3

    def test_failed_session_build_is_retried(self):
        """
        Given: A sim whose first session build fails
        When: The session is used again
        Then: The build is retried, rather than the sim running without a session
        """
        model = models_for_tests.gather_concat_model()
        sim = QuantizationSimModel(model)
        with patch(
            "aimet_onnx.quantsim.OrtInferenceSession",
            side_effect=RuntimeError("out of memory"),
        ):
            with pytest.raises(RuntimeError, match="out of memory"):
                sim.session
        sim.session.run(None, make_dummy_input(model))

    def test_session_build_does_not_copy_model(self):
        """
        Given: A sim (at LLM scale, a deep copy of its model costs minutes per session build
               and a second copy of the model in memory)
        When: Its session is rebuilt
        Then: The sim model is neither deep-copied nor changed, and the session computes
              exactly what a session built from the sim's ModelProto does
        """
        model = single_residual_model().model
        dummy_input = make_dummy_input(model)
        sim = QuantizationSimModel(model)
        sim.compute_encodings([dummy_input])
        serialized = sim.model.model.SerializeToString()

        with patch.object(aimet_onnx.utils, "copy") as utils_copy:
            utils_copy.deepcopy.side_effect = AssertionError("sim model deep-copied")
            sim._rebuild_session()
        assert sim.model.model.SerializeToString() == serialized

        reference = OrtInferenceSession(
            sim.model.model, sim.providers, session_options=sim._ort_session_options
        )
        for out, ref in zip(
            sim.session.run(None, dummy_input), reference.run(None, dummy_input)
        ):
            np.testing.assert_array_equal(out, ref)

    def test_clamp_activation_encodings(self):
        model = models_for_tests.matmul_add_model()
        dummy_input = {
            "model_input": np.expand_dims(np.identity(8, np.float32), axis=(0, 1))
        }
        quantsim_config = {
            "defaults": {
                "hw_version": "V73",
                "ops": {"is_output_quantized": "True"},
                "params": {"is_quantized": "True", "is_symmetric": "False"},
                "per_channel_quantization": "False",
                "strict_symmetric": "False",
                "unsigned_symmetric": "False",
            },
            "params": {},
            "op_type": {},
            "supergroups": [],
            "model_input": {"is_input_quantized": "True"},
            "model_output": {"is_output_quantized": "True"},
        }

        with tempfile.TemporaryDirectory() as tempdir:
            with open(os.path.join(tempdir, "quantsim_config.json"), "w") as f:
                json.dump(quantsim_config, f)

            sim = QuantizationSimModel(
                model,
                path=tempdir,
                config_file=os.path.join(tempdir, "quantsim_config.json"),
            )

            sim.compute_encodings([dummy_input])
            clamp_activation_encodings(sim, 100.0)

            sim.export(tempdir, "matmul_add_quantsim")

            with open(
                os.path.join(tempdir, "matmul_add_quantsim.encodings")
            ) as json_file:
                encodings = json.load(json_file)

            activation_encodings = {
                encoding["name"]: encoding
                for encoding in encodings["activation_encodings"]
            }
            add_act_encoding = activation_encodings["add_1.output"]
            matmul_act_encoding = activation_encodings["matmul_2.output"]

            assert (
                round(
                    add_act_encoding["scale"][0] * (255 + add_act_encoding["offset"][0])
                )
                == 100.0
            )
            assert (
                round(
                    matmul_act_encoding["scale"][0]
                    * (255 + matmul_act_encoding["offset"][0])
                )
                == 100.0
            )

    def test_matmul_with_constant_first_input(self):
        model = models_for_tests.matmul_with_constant_first_input()
        quantsim_config = {
            "defaults": {
                "hw_version": "V73",
                "ops": {"is_output_quantized": "True"},
                "params": {"is_quantized": "True", "is_symmetric": "False"},
                "per_channel_quantization": "False",
                "strict_symmetric": "False",
                "unsigned_symmetric": "False",
            },
            "params": {},
            "op_type": {"Unsqueeze": {"is_output_quantized": "False"}},
            "supergroups": [],
            "model_input": {"is_input_quantized": "True"},
            "model_output": {"is_output_quantized": "True"},
        }

        with tempfile.TemporaryDirectory() as tempdir:
            with open(os.path.join(tempdir, "quantsim_config.json"), "w") as f:
                json.dump(quantsim_config, f)

            sim = QuantizationSimModel(
                model,
                path=tempdir,
                config_file=os.path.join(tempdir, "quantsim_config.json"),
                activation_type="int16",
            )
            assert sim.qc_quantize_op_dict["model_input"].enabled
            assert sim.qc_quantize_op_dict["model_input"].use_symmetric_encodings
            assert sim.qc_quantize_op_dict["matmul.weight"].enabled

    def test_matmul_with_constant_second_input(self):
        model = models_for_tests.weight_matmul_model()
        quantsim_config = {
            "defaults": {
                "hw_version": "V69",
                "ops": {"is_output_quantized": "True"},
                "params": {"is_quantized": "True", "is_symmetric": "False"},
                "per_channel_quantization": "False",
                "strict_symmetric": "False",
                "unsigned_symmetric": "False",
            },
            "params": {},
            "op_type": {},
            "supergroups": [],
            "model_input": {"is_input_quantized": "True"},
            "model_output": {"is_output_quantized": "True"},
        }

        with tempfile.TemporaryDirectory() as tempdir:
            with open(os.path.join(tempdir, "quantsim_config.json"), "w") as f:
                json.dump(quantsim_config, f)

            sim = QuantizationSimModel(
                model,
                path=tempdir,
                config_file=os.path.join(tempdir, "quantsim_config.json"),
                param_type="int4",
                activation_type="int16",
            )
            """
            Exception rule should not be applied to non-dynamic matmuls
            """
            assert sim.qc_quantize_op_dict["weight"].bitwidth == 4

    @pytest.mark.parametrize("fuse_supergroups", [True, False])
    @pytest.mark.parametrize("per_channel", [True, False])
    def test_matmul_add_bias_quantizer(self, per_channel: bool, fuse_supergroups):
        quantsim_config = {
            "defaults": {
                "ops": {"is_output_quantized": "True"},
                "params": {"is_quantized": "True", "is_symmetric": "True"},
                "per_channel_quantization": str(per_channel),
                "strict_symmetric": "False",
                "unsigned_symmetric": "False",
            },
            "params": {"bias": {"is_quantized": "False"}},
            "op_type": {},
            "supergroup_pass_list": ["MatmulAdd"],
            "supergroups": [],
            "model_input": {"is_input_quantized": "True"},
            "model_output": {"is_output_quantized": "True"},
        }

        """
        Given: Model that contains matmul-add sequence that can be interpreted as
               weight_matmul - bias_add
        """
        model = models_for_tests.matmul_bias_add_model()
        """
        When: Create QuantizationSimModel
        Then:
          1) Bias quantizer should be disabled
          2) Bias quantizer should follow the same granularity as weight quantizer
          3) get_op_quantizer should return bias quantizer of Add
        """
        with tempfile.TemporaryDirectory() as tempdir:
            config_file = os.path.join(tempdir, "quantsim_config.json")
            with open(config_file, "w") as f:
                json.dump(quantsim_config, f)
            with patch_fuse_supergroups(fuse_supergroups):
                sim = QuantizationSimModel(model, config_file=config_file)

        input_qtzr = sim.qc_quantize_op_dict[f"input"]
        weight_qtzr = sim.qc_quantize_op_dict[f"matmul.weight"]
        bias_qtzr = sim.qc_quantize_op_dict[f"add.bias"]
        assert not bias_qtzr.enabled
        assert (
            bias_qtzr.quant_info.usePerChannelMode
            == weight_qtzr.quant_info.usePerChannelMode
        )

        if not fuse_supergroups:
            _, _, param_quantizers = sim.get_op_quantizers(
                sim.connected_graph._ops["add"]
            )
            assert list(param_quantizers.values()) == [bias_qtzr]

        """
        When: Concretize int32 bias quantizers
        Then: Bias scale should be derived as input_scale * weight_scale of matmul
        """
        with aimet_onnx.compute_encodings(sim):
            _ = sim.session.run(
                None, {"input": np.random.randn(10, 10).astype(np.float32)}
            )

        with sim._concretize_int32_bias_quantizers():
            bias_qtzr = sim.qc_quantize_op_dict[f"add.bias"]
            assert bias_qtzr.enabled
            bias_scale = (np.array(bias_qtzr.export_encodings("2.0.0")["y_scale"]),)
            expected = np.array(
                weight_qtzr.export_encodings("2.0.0")["y_scale"]
            ) * np.array(input_qtzr.export_encodings("2.0.0")["y_scale"])
            assert np.allclose(bias_scale, expected)

            dummy_input = {"input": np.random.randn(10, 10).astype(np.float32)}
            dummy_output = sim.session.run(None, dummy_input)

        # Bias quantizer should be disabled after context manager
        bias_qtzr = sim.qc_quantize_op_dict[f"add.bias"]
        assert not bias_qtzr.enabled

        quantized_model = sim.to_onnx_qdq(export_int32_bias=True)
        assert not _has_aimet_supergroups(quantized_model)
        quantized_model_session = ort.InferenceSession(
            quantized_model.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        _ = quantized_model_session.run(
            None, {"input": np.random.randn(10, 10).astype(np.float32)}
        )

        # Making sure that the qdq graph is runnable
        qdq_output = quantized_model_session.run(None, dummy_input)

    @pytest.mark.parametrize("tqp_channel_axis", [None, 0])
    def test_per_channel_export_emits_axis_without_tqp_axis(self, tqp_channel_axis):
        """
        A per-channel quantizer (vector scale) must export an `axis`, sourced from
        quant_info.channelAxis, regardless of tensor_quantizer_params.channel_axis --
        which is unset for the fused/derived int32 bias quantizers that triggered this.
        Otherwise the DequantizeLinear is invalid for the 1-D bias tensor.
        """
        from aimet_onnx.common import libquant_info
        from aimet_onnx.qc_quantize_op import QcQuantizeOp, TensorQuantizerParams

        num_channels = 8
        tqp = TensorQuantizerParams([num_channels])
        tqp.channel_axis = tqp_channel_axis
        tqp.block_axis = None

        qtzr = QcQuantizeOp(
            quant_info=libquant_info.QcQuantizeInfo(),
            tensor_quantizer_params=tqp,
            op_mode=libpymo.TensorQuantizerOpMode.oneShotQuantizeDequantize,
        )
        qtzr.enabled = True
        qtzr.bitwidth = 32
        qtzr.use_symmetric_encodings = True

        # Put the quantizer in per-channel mode (vector scale shaped by channelAxis).
        qtzr.quant_info.usePerChannelMode = True
        qtzr.quant_info.channelAxis = 0
        qtzr.quant_info.blockAxis = 0
        qtzr.quant_info.blockSize = 0
        qtzr._tensor_quantizer = qtzr._build_tensor_quantizer()

        encodings = []
        for scale in np.linspace(1e-4, 1e-3, num_channels):
            enc = libpymo.TfEncoding()
            enc.bw = 32
            enc.delta = float(scale)
            enc.offset = -(2**31)
            enc.min = float(scale) * -(2**31)
            enc.max = float(scale) * (2**31 - 1)
            encodings.append(enc)
        qtzr.load_encodings(encodings)

        exported = qtzr.export_encodings("2.0.0")
        assert len(exported["y_scale"]) == num_channels
        assert exported.get("axis") == 0

    @pytest.mark.parametrize(
        "per_channel, weight_encoding",
        [
            (
                True,
                {
                    "bw": 8,
                    "dtype": "INT",
                    "enc_type": "PER_TENSOR",
                    "is_sym": True,
                    "offset": [0.0],
                    "scale": [0.023529411764705882],
                },
            ),
            (
                False,
                {
                    "bw": 8,
                    "dtype": "INT",
                    "enc_type": "PER_CHANNEL",
                    "is_sym": True,
                    "offset": [0.0] * 8,
                    "scale": [0.023529411764705882] * 8,
                },
            ),
        ],
    )
    def test_concretize_bias_qtzr_with_mismatched_setting(
        self, per_channel, weight_encoding
    ):
        quantsim_config = {
            "defaults": {
                "ops": {"is_output_quantized": "True"},
                "params": {"is_quantized": "True", "is_symmetric": "True"},
                "per_channel_quantization": str(per_channel),
                "strict_symmetric": "False",
                "unsigned_symmetric": "False",
            },
            "params": {},
            "op_type": {},
            "supergroups": [],
            "model_input": {"is_input_quantized": "True"},
            "model_output": {"is_output_quantized": "True"},
        }

        """
        Given: Model that contains matmul-add sequence that can be interpreted as
               weight_matmul - bias_add
        """
        model = models_for_tests.conv_relu()
        input_enc = {
            "name": "input",
            "bw": 8,
            "dtype": "INT",
            "enc_type": "PER_TENSOR",
            "is_sym": False,
            "offset": [0.0],
            "scale": [1.0],
        }
        encodings = {
            "param_encodings": [{**weight_encoding, "name": "conv_weight"}],
            "activation_encodings": [input_enc],
            "version": "1.0.0",
        }

        with tempfile.TemporaryDirectory() as tempdir:
            config_file = os.path.join(tempdir, "quantsim_config.json")
            with open(config_file, "w") as f:
                json.dump(quantsim_config, f)
                f.close()

            enc_overrides = os.path.join(tempdir, "enc_overrides.encodings")
            with open(enc_overrides, "w") as f:
                json.dump(encodings, f)
                f.close()

            sim = QuantizationSimModel(model, config_file=config_file)

            """
            When Quantsim is instantiated with PTQ, and the PCQ weight encodings are loaded into Qsim,
            the weight quantizer setting changes to PCQ and vice-versa
            """

            if per_channel:
                assert sim.qc_quantize_op_dict[
                    "conv_weight"
                ].quant_info.usePerChannelMode
            else:
                assert not sim.qc_quantize_op_dict[
                    "conv_weight"
                ].quant_info.usePerChannelMode

            load_encodings_to_sim(
                sim, enc_overrides, strict=False, allow_overwrite=False
            )

            if per_channel:
                assert not sim.qc_quantize_op_dict[
                    "conv_weight"
                ].quant_info.usePerChannelMode
            else:
                assert sim.qc_quantize_op_dict[
                    "conv_weight"
                ].quant_info.usePerChannelMode

            sim.compute_encodings([make_dummy_input(model)])

            """
            When Quantsim is instantiated with PTQ, and the PCQ weight encodings are loaded into Qsim,
            the weight quantizer setting changes to PCQ. Now, when concretizing bias quantizers,
            the bias quantizer setting should also change to PCQ (based on weight quantizer) and vice-versa.
            """
            if per_channel:
                assert sim.qc_quantize_op_dict["conv_bias"].quant_info.usePerChannelMode
            else:
                assert not sim.qc_quantize_op_dict[
                    "conv_bias"
                ].quant_info.usePerChannelMode

            sim._concretize_int32_bias_quantizers()

            if per_channel:
                assert not sim.qc_quantize_op_dict[
                    "conv_bias"
                ].quant_info.usePerChannelMode
            else:
                assert sim.qc_quantize_op_dict["conv_bias"].quant_info.usePerChannelMode

    def test_identity_conv_perchannel(self):
        model = models_for_tests.conv_with_weight_identity_input()

        with tempfile.TemporaryDirectory() as tempdir:
            sim = QuantizationSimModel(
                model, config_file=get_path_for_per_channel_config()
            )
            assert sim.qc_quantize_op_dict[
                "identity.input"
            ].quant_info.usePerChannelMode
            assert sim.qc_quantize_op_dict["identity.input"].quant_info.channelAxis == 0

    @pytest.mark.skip_on_windows_arm64(
        "onnxruntime_extensions is not available on Windows ARM64"
    )
    def test_customop_model(self, tmp_dir):
        from onnxruntime_extensions import get_library_path

        model = models_for_tests.custom_op_model()
        sim = QuantizationSimModel(
            model, user_onnx_libs=[get_library_path()], path=tmp_dir
        )
        assert {
            "model_input",
            "output",
            "model_output",
            "y",
            "z",
        } == sim.qc_quantize_op_dict.keys()

    def test_set_and_freeze_param_encodings(self):
        torch.manual_seed(0)
        np.random.seed(0)
        model = single_residual_model().model
        model_2 = copy.deepcopy(model)
        dummy_tensor = {"input": np.random.rand(1, 3, 32, 32).astype(np.float32)}
        with tempfile.TemporaryDirectory() as tempdir:
            sim = QuantizationSimModel(model)
            sim.compute_encodings([dummy_tensor])
            pre_load_out = sim.session.run(None, dummy_tensor)
            new_encoding = libpymo.TfEncoding()
            new_encoding.min = -16.0
            new_encoding.max = 15.875
            new_encoding.bw = 8
            new_encoding.delta = 0.125
            new_encoding.offset = -128
            sim.qc_quantize_op_dict["conv3.weight"].load_encodings([new_encoding] * 8)
            post_load_out = sim.session.run(None, dummy_tensor)

            sim.export(tempdir, "onnx_sim")

            del sim

            sim = QuantizationSimModel(model_2)
            sim.compute_encodings([dummy_tensor])
            pre_load_out_2 = sim.session.run(None, dummy_tensor)

            with open(os.path.join(tempdir, "onnx_sim.encodings"), "r") as f:
                encodings = json.load(f)

            with open(os.path.join(tempdir, "param_encodings.json"), "w") as f:
                json.dump(encodings["param_encodings"], f, sort_keys=True, indent=4)

            sim.set_and_freeze_param_encodings(
                os.path.join(tempdir, "param_encodings.json")
            )
            post_load_out_2 = sim.session.run(None, dummy_tensor)

            assert np.allclose(pre_load_out, pre_load_out_2)
            assert np.allclose(post_load_out, post_load_out_2)

    def test_set_and_freeze_param_encodings_with_full_encodings(self):
        torch.manual_seed(0)
        np.random.seed(0)
        model = single_residual_model().model
        model_2 = copy.deepcopy(model)
        model_3 = copy.deepcopy(model)
        model_4 = copy.deepcopy(model)
        dummy_tensor = {"input": np.random.rand(1, 3, 32, 32).astype(np.float32)}
        with tempfile.TemporaryDirectory() as tempdir:
            sim = QuantizationSimModel(model)
            sim.compute_encodings([dummy_tensor])
            pre_load_out = sim.session.run(None, dummy_tensor)
            new_encoding = libpymo.TfEncoding()
            new_encoding.min = -16.0
            new_encoding.max = 15.875
            new_encoding.bw = 8
            new_encoding.delta = 0.125
            new_encoding.offset = -128
            sim.qc_quantize_op_dict["conv3.weight"].load_encodings([new_encoding] * 8)
            post_load_out = sim.session.run(None, dummy_tensor)

            sim.export(tempdir, "onnx_sim_0_6_1", encoding_version="0.6.1")
            sim.export(tempdir, "onnx_sim_1_0_0", encoding_version="1.0.0")
            sim.export(tempdir, "onnx_sim_2_0_0", encoding_version="2.0.0")

            del sim

            sim = QuantizationSimModel(model_2)
            sim.compute_encodings([dummy_tensor])
            pre_load_out_2 = sim.session.run(None, dummy_tensor)

            sim.set_and_freeze_param_encodings(
                os.path.join(tempdir, "onnx_sim_0_6_1.encodings")
            )
            post_load_out_2 = sim.session.run(None, dummy_tensor)

            del sim

            sim = QuantizationSimModel(model_3)
            sim.compute_encodings([dummy_tensor])
            pre_load_out_3 = sim.session.run(None, dummy_tensor)

            sim.set_and_freeze_param_encodings(
                os.path.join(tempdir, "onnx_sim_1_0_0.encodings")
            )
            post_load_out_3 = sim.session.run(None, dummy_tensor)

            del sim

            sim = QuantizationSimModel(model_4)
            sim.compute_encodings([dummy_tensor])
            pre_load_out_4 = sim.session.run(None, dummy_tensor)

            sim.set_and_freeze_param_encodings(
                os.path.join(tempdir, "onnx_sim_2_0_0.encodings")
            )
            post_load_out_4 = sim.session.run(None, dummy_tensor)

            assert np.allclose(pre_load_out, pre_load_out_2)
            assert np.allclose(post_load_out, post_load_out_2)
            assert np.allclose(pre_load_out, pre_load_out_3)
            assert np.allclose(post_load_out, post_load_out_3)
            assert np.allclose(pre_load_out, pre_load_out_4)
            assert np.allclose(post_load_out, post_load_out_4)

    @pytest.mark.parametrize(
        "model_factory,             input_shape, block_size, lpbq",
        [
            (single_residual_model, (1, 3, 32, 32), None, False),
            (single_residual_model, (1, 3, 32, 32), 4, False),
            (single_residual_model, (1, 3, 32, 32), 4, True),
            (transposed_conv_model, (10, 10, 4, 4), None, False),
            (transposed_conv_model, (10, 10, 4, 4), 5, False),
            (transposed_conv_model, (10, 10, 4, 4), 5, True),
            (instance_norm_model, (2, 10, 24, 24), None, False),
            (layernorm_model, (1, 4, 64, 64), None, False),
        ],
    )
    def test_detect_bias_overflow(
        self, model_factory, input_shape, block_size, lpbq, tmp_dir
    ):
        torch.manual_seed(0)
        np.random.seed(0)
        model = model_factory()
        input = np.random.randn(*input_shape).astype(np.float32)

        dummy_tensor = {"input": input}

        sim = QuantizationSimModel(
            copy.deepcopy(model),
            param_type=aimet_onnx.int16,
            activation_type=aimet_onnx.int16,
        )
        if block_size:
            op_types = ("Conv", "ConvTranspose", "Gemm")
            if lpbq:
                set_grouped_blockwise_quantization_for_weights(
                    sim,
                    op_types,
                    bitwidth=4,
                    decompressed_bw=16,
                    block_size=block_size,
                    strict=False,
                )
            else:
                set_blockwise_quantization_for_weights(
                    sim,
                    op_types,
                    bitwidth=16,
                    symmetric=True,
                    block_size=block_size,
                    strict=False,
                )
        """
        When: Update bias values to very large value
        """
        linear_ops_with_bias = {
            op: sim._get_weight_and_bias(op)
            for op in sim.connected_graph.get_all_ops().values()
            if op.type in ("Conv", "ConvTranspose", "Gemm")
        }
        for _, (__, bias) in linear_ops_with_bias.items():
            if bias is None:
                continue
            current = sim.ir_model.graph.initializers[bias.name].const_value.numpy()
            new_bias = np.full_like(
                current, 100
            )  # Ensures that we exceed int32 range for all bias values.
            print(f"Updated bias: {bias.name}")
            sim.set_param_value(bias.name, new_bias)

        adj_weight_scale = sim._adjust_weight_scales_against_overflow
        sim._adjust_weight_scales_against_overflow = lambda: None
        sim.compute_encodings([dummy_tensor])
        sim.export(tmp_dir, "before_weight_adj")
        with open(os.path.join(tmp_dir, "before_weight_adj.encodings")) as f:
            encodings = json.load(f)
            before_weight_adj = {
                enc["name"]: enc
                for enc in itertools.chain(
                    encodings["activation_encodings"], encodings["param_encodings"]
                )
            }

        """
        When: Call compute_encodings and export
        """
        sim._adjust_weight_scales_against_overflow = adj_weight_scale
        sim.compute_encodings([dummy_tensor])
        sim.export(tmp_dir, "after_weight_adj", export_int32_bias=True)

        with open(os.path.join(tmp_dir, "after_weight_adj.encodings")) as f:
            encodings = json.load(f)
            after_weight_adj = {
                enc["name"]: enc
                for enc in itertools.chain(
                    encodings["activation_encodings"], encodings["param_encodings"]
                )
            }
        for op, (weight, bias) in linear_ops_with_bias.items():
            if bias is None:
                continue

            input, *_ = op.inputs
            bias_scale = np.array(after_weight_adj[bias.name]["scale"])
            weight_scale = np.array(after_weight_adj[weight.name]["scale"])
            weight_qtzr = sim.qc_quantize_op_dict[weight.name]
            input_qtzr = sim._get_enabled_quantizer(input.name)
            input_scale = input_qtzr._get_scale()

            bias_proto = sim.model.get_initializer(bias.name) or next(
                iter(
                    node.attribute[0].t
                    for node in sim.model.graph().node
                    if node.output == [bias.name]
                )
            )
            bias_value = onnx.numpy_helper.to_array(bias_proto)

            """
            Then: If the Bias is in exported encodings, then the bias_quantized value should be clipped to 2.14748365e+09
                  For BQ/LPBQ quantizers, bias_quantized values can be greater than 2.14748365e+09, since weight adjustment is not applied.
            """
            bias_quantized = bias_value / bias_scale

            if not block_size:
                assert np.all(bias_quantized < 2**31)
            else:
                """
                Then: If the Bias is in exported encodings, then the adjusted weight scale must match (bias_float/(2**31 * input_scale))
                      For BQ/LPBQ scales, not weight scales adjustment applied, so it should match before the weight adjustment scale.
                """
                if weight_qtzr.quant_info.blockSize:
                    expected_weight_scale = np.array(
                        before_weight_adj[weight.name]["scale"]
                    )  # Before and after scales should be same for BQ/LPBQ
                else:
                    expected_weight_scale = bias_value / (2**31 * input_scale)
                assert np.allclose(weight_scale, expected_weight_scale)

    def test_concat_requantize_pairs(self):
        """
        Given:
            -> Sigmoid -+------> Concat ->
                        +-> x2 --^
        When: Exporting with to_onnx_qdq()
        Then: Sigmoid output should be requantized with Concat output encoding.
              Output of x2 shouldn't be requantized, since its encoding already
              matches Concat output encoding.

            -> Sigmoid -> QDQ_sigmoid -+-------> QDQ_out' -> Concat -> QDQ_out ->
                                       +-> x2 -> QDQ_x2 -----^
        """
        model = sigmoid_add_concat_model()
        dummy_input = make_dummy_input(model)

        sim = QuantizationSimModel(model, dummy_input=dummy_input)
        sim.compute_encodings([dummy_input])

        enc_branch1 = sim.qc_quantize_op_dict["sigmoid_out"].get_encodings()[0]
        enc_branch2 = sim.qc_quantize_op_dict["add_out"].get_encodings()[0]
        enc_concat_out = sim.qc_quantize_op_dict["out"].get_encodings()[0]
        assert (enc_branch1.delta, enc_branch1.offset) != (
            enc_concat_out.delta,
            enc_concat_out.offset,
        )
        assert (enc_branch2.delta, enc_branch2.offset) == (
            enc_concat_out.delta,
            enc_concat_out.offset,
        )

        qdq_model = sim.to_onnx_qdq()

        concat_node = next(
            node for node in qdq_model.graph.node if node.op_type == "Concat"
        )
        concat_in0_producer, concat_in1_producer = (
            next(node for node in qdq_model.graph.node if inp in node.output)
            for inp in concat_node.input
        )
        concat_output_q = next(
            node for node in qdq_model.graph.node if concat_node.output[0] in node.input
        )
        name_to_init = {init.name: init for init in qdq_model.graph.initializer}

        def scale_value(node):
            return onnx.numpy_helper.to_array(name_to_init[node.input[1]])

        """
        Then: sigmoid's path into Concat goes through an *extra* requantize Q/DQ pair
        (sharing concat_out's scale) on top of its own Q/DQ pair
        """
        assert concat_in0_producer.op_type == "DequantizeLinear"
        requantize_q = next(
            node
            for node in qdq_model.graph.node
            if concat_in0_producer.input[0] in node.output
        )
        assert requantize_q.op_type == "QuantizeLinear"
        assert np.array_equal(scale_value(requantize_q), scale_value(concat_output_q))
        own_dq = next(
            node
            for node in qdq_model.graph.node
            if requantize_q.input[0] in node.output
        )
        assert own_dq.op_type == "DequantizeLinear"
        assert not np.array_equal(scale_value(own_dq), scale_value(requantize_q))

        """
        Then: branch2's path into Concat is just its own single Q/DQ pair -- no
        extra requantize pair, since its encoding already matches concat_out's
        """
        assert concat_in1_producer.op_type == "DequantizeLinear"
        assert np.array_equal(
            scale_value(concat_in1_producer), scale_value(concat_output_q)
        )


@torch.no_grad()
@pytest.mark.parametrize(
    "module_factory",
    [
        partial(torch.nn.Conv2d, 10, 10, 3, bias=True),
        partial(torch.nn.Conv2d, 10, 10, 3, bias=False),
        partial(torch.nn.ConvTranspose2d, 10, 10, 3, bias=True),
        partial(torch.nn.ConvTranspose2d, 10, 10, 3, bias=False),
        partial(torch.nn.Linear, 10, 10, bias=True),
        partial(torch.nn.Linear, 10, 10, bias=False),
    ],
)
def test_htp_overflow_protection(tmp_path, module_factory):
    """
    Given:
        Conv, Gemm, or MatMul with (1) tiny weight scale and (2) output scale >> input scale
    """
    dummy_input = torch.ones(1, 10, 10, 10)
    module = module_factory()

    weight = (
        module.weight
        if isinstance(module, (torch.nn.Conv2d, torch.nn.Linear))
        else module.weight.transpose(0, 1)
    )
    # Expected weight scale @ channel 0: 1.0
    weight[0].copy_(-(2**7))
    # Expected weight scale @ channel 1: 1.0
    weight[1].copy_(2**7 - 1)
    # Expected weight scale @ channel 2: 2**-23 (float32 epsilon)
    weight[2:].copy_(1e-6)

    if module.bias is not None:
        module.bias.zero_()

    # Expected output_scale: > input_scale * 2**7
    #
    # Expected requant scale @ channel 2:
    #   input_scale * weight_scale / output_scale < 2**-30
    #
    # Expected accumulator bias:
    #   round(bias / (input_scale * weight_scale)) + round(output_offset / requant_scale)
    #   =                0                         + round(-2**15 / requant_scale)
    #   < -2**45

    torch.onnx.export(
        module,
        (dummy_input,),
        tmp_path / "model.onnx",
        input_names=["input"],
        output_names=["output"],
        dynamo=False,
    )

    """
    When: Create quantsim
    Then:
      1. Requantization scale must be > 2**-24
      2. Accumulator bias must be within int32 range
    """
    sim = QuantizationSimModel(
        onnx.load(tmp_path / "model.onnx"),
        config_file="htp_v73",
        param_type=aimet_onnx.int8,
        activation_type=aimet_onnx.int16,
    )
    sim.compute_encodings([{"input": dummy_input.numpy()}])

    input_scale = sim.qc_quantize_op_dict["input"]._get_scale()
    output_scale = sim.qc_quantize_op_dict["output"]._get_scale()
    output_offset = sim.qc_quantize_op_dict["output"]._get_offset()
    for name, weight_qtzr in sim.qc_quantize_op_dict.items():
        if name not in ("input", "output", "bias"):
            weight_scale = weight_qtzr._get_scale()

    # Requantization scale should be > 2**-24
    requant_scale = input_scale * weight_scale / output_scale
    assert np.all(requant_scale > 2**-24)

    # Accumulator bias should be witin int32 range
    accumulator_bias = np.abs(output_offset / requant_scale)
    assert np.all(np.abs(accumulator_bias) < 2**31)

    # Weight scales should remain unchanged if they already satisfy both conditions
    assert np.all(weight_scale[0:2] == 1.0)


def _gemm_model(weight: np.ndarray, bias: np.ndarray, trans_b: bool, M: int):
    N = weight.shape[0] if trans_b else weight.shape[1]
    K = weight.shape[1] if trans_b else weight.shape[0]
    graph = onnx.helper.make_graph(
        [
            onnx.helper.make_node(
                "Gemm", ["x", "W", "C"], ["y"], name="gemm", transB=int(trans_b)
            )
        ],
        "gemm",
        [onnx.helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [M, K])],
        [onnx.helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [M, N])],
        initializer=[
            onnx.numpy_helper.from_array(weight, "W"),
            onnx.numpy_helper.from_array(bias, "C"),
        ],
    )
    model = onnx.helper.make_model(
        graph, opset_imports=[onnx.helper.make_opsetid("", 17)]
    )
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    return model


@pytest.mark.parametrize("trans_b", [False, True])
@pytest.mark.parametrize("per_channel", [True, False])
@pytest.mark.parametrize(
    "bias_shape, per_channel_bias",
    [
        ((4,), True),
        ((1, 4), True),
        ((6, 4), True),  # e.g. OWLv2 box head: per-patch [num_patches, 4] C
        ((6, 1), False),  # broadcasts along the channel axis
        ((1,), False),
        ((), False),
    ],
)
def test_gemm_with_broadcast_bias(
    tmp_path, bias_shape, per_channel_bias, per_channel, trans_b
):
    """
    Given: Gemm whose C has any shape that broadcasts to the [M, N] output
    When: compute_encodings and export with int32 bias
    Then: 1. C is quantized as the Gemm's bias param, with a channel axis on its last dim
          2. Bias follows the weight's granularity: per-channel scales equal to
             input_scale * weight_scale if C has a channel dim, otherwise one scale
          3. Quantsim output stays close to the float output
    """
    M, K, N = 6, 8, 4
    rng = np.random.default_rng(0)
    weight = rng.standard_normal((N, K) if trans_b else (K, N)).astype(np.float32)
    bias = rng.standard_normal(bias_shape).astype(np.float32)
    model = _gemm_model(weight, bias, trans_b, M)

    sim = QuantizationSimModel(
        model, param_type=aimet_onnx.int8, activation_type=aimet_onnx.int16
    )
    gemm = sim.connected_graph.get_op_from_module_name("gemm")
    _, bias_product = sim._get_weight_and_bias(gemm)
    assert bias_product is not None and bias_product.name == "C"
    assert "C" in sim.param_names

    bias_qtzr = sim.qc_quantize_op_dict["C"]
    if bias_shape:
        assert bias_qtzr.tensor_quantizer_params.channel_axis == len(bias_shape) - 1

    if not per_channel:
        sim.qc_quantize_op_dict["W"].enable_per_channel_quantization(False)

    x = rng.standard_normal((M, K)).astype(np.float32)
    sim.compute_encodings([{"x": x}])
    sim.export(tmp_path, "model", export_int32_bias=True)

    with open(tmp_path / "model.encodings") as f:
        encodings = json.load(f)
    encodings = {
        enc["name"]: enc
        for enc in itertools.chain(
            encodings["activation_encodings"], encodings["param_encodings"]
        )
    }
    bias_enc, weight_enc, input_enc = encodings["C"], encodings["W"], encodings["x"]
    assert bias_enc["bw"] == 32
    assert len(weight_enc["scale"]) == (N if per_channel else 1)

    if per_channel and per_channel_bias:
        assert bias_enc["enc_type"] == "PER_CHANNEL"
        assert np.allclose(
            bias_enc["scale"],
            np.array(input_enc["scale"]) * np.array(weight_enc["scale"]),
        )
    else:
        assert len(bias_enc["scale"]) == 1

    out = sim.session.run(None, {"x": x})[0]
    expected = x @ (weight.T if trans_b else weight) + bias
    assert np.allclose(out, expected, atol=0.1)


@pytest.mark.parametrize("fuse_supergroups", [True, False])
@pytest.mark.parametrize("bias_shape", [(4,), (1,)])
def test_matmul_add_with_broadcast_bias(tmp_path, bias_shape, fuse_supergroups):
    """
    Given: MatMul -> Add whose static rank-1 addend broadcasts to the [M, N] output
    When: compute_encodings and export with int32 bias
    Then: The addend is quantized as an int32 bias, and quantsim output stays close to float
    """
    M, K, N = 6, 8, 4
    rng = np.random.default_rng(0)
    weight = rng.standard_normal((K, N)).astype(np.float32)
    bias = rng.standard_normal(bias_shape).astype(np.float32)
    graph = onnx.helper.make_graph(
        [
            onnx.helper.make_node("MatMul", ["x", "W"], ["xw"], name="matmul"),
            onnx.helper.make_node("Add", ["xw", "B"], ["y"], name="add"),
        ],
        "matmul_add",
        [onnx.helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [M, K])],
        [onnx.helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [M, N])],
        initializer=[
            onnx.numpy_helper.from_array(weight, "W"),
            onnx.numpy_helper.from_array(bias, "B"),
        ],
    )
    model = onnx.helper.make_model(
        graph, opset_imports=[onnx.helper.make_opsetid("", 17)]
    )
    model.ir_version = 8

    with patch_fuse_supergroups(fuse_supergroups):
        sim = QuantizationSimModel(
            model, param_type=aimet_onnx.int8, activation_type=aimet_onnx.int16
        )
    x = rng.standard_normal((M, K)).astype(np.float32)
    sim.compute_encodings([{"x": x}])
    sim.export(tmp_path, "model", export_int32_bias=True)

    with open(tmp_path / "model.encodings") as f:
        encodings = json.load(f)
    # The unfused MatMul + Add exports its bias among activation encodings
    (bias_enc,) = [
        enc
        for enc in itertools.chain(
            encodings["activation_encodings"], encodings["param_encodings"]
        )
        if enc["name"] == "B"
    ]
    assert bias_enc["bw"] == 32
    assert len(bias_enc["scale"]) == (N if bias_shape == (N,) else 1)

    out = sim.session.run(None, {"x": x})[0]
    assert np.allclose(out, x @ weight + bias, atol=0.1)


@pytest.mark.parametrize("bias_shape", [(4,), (6, 4)])
def test_gemm_broadcast_bias_overflow(bias_shape):
    """
    Given: Gemm whose C is large enough to overflow int32 at the calibrated weight scale
    When: compute_encodings
    Then: Weight scale is raised per channel so that max |C| along each channel fits int32
    """
    M, K, N = 6, 8, 4
    rng = np.random.default_rng(0)
    weight = rng.uniform(-1e-3, 1e-3, (K, N)).astype(np.float32)
    bias = rng.uniform(-1, 1, bias_shape).astype(np.float32)
    bias[..., 0] *= 1e6  # Only channel 0 should need its weight scale raised
    model = _gemm_model(weight, bias, False, M)

    sim = QuantizationSimModel(
        model, param_type=aimet_onnx.int8, activation_type=aimet_onnx.int16
    )
    x = rng.uniform(-1e-3, 1e-3, (M, K)).astype(np.float32)
    sim.compute_encodings([{"x": x}])

    input_scale = sim.qc_quantize_op_dict["x"]._get_scale()
    weight_scale = sim.qc_quantize_op_dict["W"]._get_scale()
    max_abs_bias = np.abs(bias).reshape(-1, N).max(axis=0)
    assert np.all(max_abs_bias / (input_scale * weight_scale) < 2**31)
    assert weight_scale[0] > weight_scale[1:].max()


@pytest.mark.parametrize("fuse_supergroups", [True, False])
@pytest.mark.parametrize(
    "model_factory,             input_shape,     block_size, lpbq, enable_mp",
    [
        (single_residual_model, (1, 3, 32, 32), None, False, True),
        (single_residual_model, (1, 3, 32, 32), None, False, False),
        (single_residual_model, (1, 3, 32, 32), 4, False, False),
        (single_residual_model, (1, 3, 32, 32), 4, True, False),
        (transposed_conv_model, (10, 10, 4, 4), None, False, False),
        (transposed_conv_model, (10, 10, 4, 4), 5, False, False),
        (transposed_conv_model, (10, 10, 4, 4), 5, True, False),
        (batchnorm_model, (10, 10, 8, 8), None, False, False),
        (batchnorm_model_constants, (10, 10, 8, 8), None, False, False),
        (instance_norm_model, (2, 10, 24, 24), None, False, False),
        (layernorm_model, (1, 4, 64, 64), None, False, False),
        # TODO: Add tests with GroupNormalization
    ],
)
def test_bias_export(
    model_factory, input_shape, block_size, lpbq, enable_mp, tmp_dir, fuse_supergroups
):
    model = model_factory()
    if fuse_supergroups:
        model = _fuse_all_supergroups(model)
    input = np.random.randn(*input_shape).astype(np.float32)

    """
    When: Call export with export_int32_bias=True
    """
    sim = QuantizationSimModel(model, quant_scheme=QuantScheme.post_training_tf)

    if block_size:
        op_types = ("Conv", "ConvTranspose", "Gemm")
        if lpbq:
            set_grouped_blockwise_quantization_for_weights(
                sim,
                op_types,
                bitwidth=4,
                decompressed_bw=8,
                block_size=block_size,
                strict=False,
            )
        else:
            set_blockwise_quantization_for_weights(
                sim,
                op_types,
                bitwidth=4,
                symmetric=True,
                block_size=block_size,
                strict=False,
            )

    if enable_mp:
        ops_with_disabled_weight_quant = [
            (wb[0].name, wb[1].name)
            for op in sim.connected_graph.get_all_ops().values()
            if (wb := sim._get_weight_and_bias(op))[1]
        ]
        # Disable weight quantizers except the last layer in the list.
        if len(ops_with_disabled_weight_quant) > 1:
            ops_with_disabled_weight_quant = ops_with_disabled_weight_quant[:-1]

        for weight, _ in ops_with_disabled_weight_quant:
            weight_qtzr = sim.qc_quantize_op_dict[weight]
            weight_qtzr.enabled = False

    sim.compute_encodings(lambda sess: sess.run(None, {"input": input}))
    sim.export(tmp_dir, "model", export_int32_bias=True)

    with open(os.path.join(tmp_dir, "model.encodings")) as f:
        encodings = json.load(f)

    exported_encodings = {
        enc["name"]: enc
        for enc in itertools.chain(
            encodings["activation_encodings"], encodings["param_encodings"]
        )
    }

    # sanity check
    if block_size:
        enc_type = "LPBQ" if lpbq else "PER_BLOCK"
        assert any(enc["enc_type"] == enc_type for enc in exported_encodings.values())

    """
    Then: If the Bias is in exported encodings, then the weight also must be in exported encodings and vice-versa
          If both are not present in the list, assertion passes.
    """
    for op in sim.connected_graph.get_all_ops().values():
        weight, bias = sim._get_weight_and_bias(op)
        if bias:
            assert (bias.name in exported_encodings) == (
                weight.name in exported_encodings
            )

    """
    Then: For linear ops such as Conv, ConvTranspose, and Gemm,
          bias encoding should be derived analytically from input and weight encodings
    """
    linear_ops_with_bias = {
        op
        for op in sim.connected_graph.get_all_ops().values()
        if op.type in ("Conv", "ConvTranspose", "Gemm")
        and "bias" in [param_type for _, param_type in op.parameters.values()]
    }

    for op in linear_ops_with_bias:
        input, weight, bias = op.inputs
        if bias.name not in exported_encodings:
            continue

        assert all(
            offset == -(2**31) for offset in exported_encodings[bias.name]["offset"]
        )

        weight_scale = np.array(exported_encodings[weight.name]["scale"])

        if exported_encodings[weight.name]["enc_type"] == "PER_BLOCK":
            weight_scale = weight_scale.reshape(
                sim.qc_quantize_op_dict[weight.name]._encoding_shape()
            )
            block_axis = 0 if op.type == "ConvTranspose" else 1
            weight_scale = weight_scale.max(axis=block_axis).flatten()

        bias_scale = np.array(exported_encodings[bias.name]["scale"])
        try:
            input_scale = np.array(exported_encodings[input.name]["scale"])
        except KeyError:
            continue  # TODO: Remove this exception. Find input scale more smartly

        assert np.allclose(bias_scale, input_scale * weight_scale)

    """
    Then: For non-linear ops such as BatchNormalization, InstanceNormalization, LayerNormalization,
          and GroupNormalization, bias encoding should be calibrated statistically
    """
    nonlinear_ops_with_bias = {
        op
        for op in sim.connected_graph.get_all_ops().values()
        if op.type
        in (
            "BatchNormalization",
            "InstanceNormalizationLayerNormalizationGroupNormalization",
        )
        and "bias" in [param_type for _, param_type in op.parameters.values()]
    }

    for op in nonlinear_ops_with_bias:
        input, weight, bias, *_ = op.inputs
        if bias.name not in exported_encodings:
            print()
            assert False
        assert all(
            offset == -(2**31) for offset in exported_encodings[bias.name]["offset"]
        )

        weight_scale = np.array(exported_encodings[weight.name]["scale"])
        bias_scale = np.array(exported_encodings[bias.name]["scale"])
        try:
            input_scale = np.array(exported_encodings[input.name]["scale"])
        except KeyError:
            continue

        bias_proto = sim.model.get_initializer(bias.name) or next(
            iter(
                node.attribute[0].t
                for node in sim.model.graph().node
                if node.output == [bias.name]
            )
        )

        bias_value = onnx.numpy_helper.to_array(bias_proto)
        expected_bias_scale = np.maximum(abs(bias_value) / 2**31, _INT32_MINIMUM_SCALE)
        assert np.allclose(bias_scale, expected_bias_scale)

    """
    When: Call _concretize_int32_bias_quantizers
    Then: export and to_onnx_qdq should work normally
    """
    # NOTE: This test was added as a regression test for a bug where
    # sim.export and sim.to_onnx_qdq fails with null pointer error
    # if the return value of _concretize_int32_bias_quantizers was garbage-collected before export.
    sim._concretize_int32_bias_quantizers()
    sim.export(tmp_dir, "model", export_int32_bias=False)
    sim.export(tmp_dir, "model", export_int32_bias=True)
    if not lpbq:
        _ = sim.to_onnx_qdq()


def test_int32_bias_export_with_dynamic_weight(tmp_dir):
    """
    Given: A Conv with dynamic input, dynamic weight, and a static bias
    When: Export int32 bias encodings
    Then: A bias encoding should be produced for the static bias tensor
    """
    np.random.seed(0)
    model = conv_with_dynamic_weight_static_bias()

    sim = QuantizationSimModel(model, quant_scheme=QuantScheme.post_training_tf)
    sim.compute_encodings([make_dummy_input(model)])

    with sim._concretize_int32_bias_quantizers():
        assert sim.qc_quantize_op_dict["conv_b"].is_initialized()

    sim.export(tmp_dir, "model", export_int32_bias=True, encoding_version="2.0.0")
    with open(os.path.join(tmp_dir, "model.encodings")) as f:
        encodings = json.load(f)

    # Bias encodings should be present in encoding file
    exported_encodings = {enc["name"]: enc for enc in encodings["encodings"]}
    assert "conv_b" in exported_encodings

    # Bias scale should equal input_scale * weight_scale, and its zero_point
    # should be zero (omitted from the encoding for symmetric quantization).
    input_scale = np.array(exported_encodings["input"]["y_scale"])
    weight_scale = np.array(exported_encodings["conv_w"]["y_scale"])
    bias_scale = np.array(exported_encodings["conv_b"]["y_scale"])
    assert np.allclose(bias_scale, input_scale * weight_scale)
    assert "y_zero_point" not in exported_encodings["conv_b"]


def test_statistical_bias_scale_fp16_bias_no_overflow():
    """
    Ensure statistical bias scale doesn't overflow in case of fp16 bias
    """
    np.random.seed(0)
    model = standalone_batchnorm((1, 4, 8, 8))
    sim = QuantizationSimModel(model)

    bias_name = "batchnorm.bias"
    bias_fp32 = np.array([1.0, 10.0, 100.0, 1000.0], dtype=np.float32)

    sim.set_param_value(bias_name, bias_fp32.astype(np.float32))

    bn_op = next(
        op
        for op in sim.connected_graph.get_all_ops().values()
        if op.type == "BatchNormalization"
    )
    constants = _get_all_constants_ir(sim._model.graph)
    scale = sim._get_statistical_bias_scale(bn_op, constants)

    floor = sim._get_bias_scale_floor(bias_name)
    expected = np.maximum(np.abs(bias_fp32.astype(np.float64)) / 2**31, floor).max()
    assert np.allclose(scale, expected)
    assert scale > _INT32_MINIMUM_SCALE * 10


def test_statistical_bias_scale_fp16_export_dtype_representable():
    """
    Regression: when the bias will be exported with an fp16 ``y_scale``, the
    scale floor must be ``fp16.tiny`` (not ``_INT32_MINIMUM_SCALE``) so that
    casting the scale to fp16 during export does not underflow to zero and
    trigger divide-by-zero in ``_quantize_const``.
    """
    np.random.seed(0)
    model = standalone_batchnorm((1, 4, 8, 8))
    sim = QuantizationSimModel(model)

    bias_name = "batchnorm.bias"
    # tiny bias values → statistical scale = abs(bias)/2**31 is far below fp16.tiny
    tiny_bias = np.array([1e-9, 1e-10, 0.0, 1e-12], dtype=np.float32)
    sim.set_param_value(bias_name, tiny_bias)

    # Simulate fp16 export dtype for this bias
    sim.activation_dtypes[bias_name] = np.float16

    bn_op = next(
        op
        for op in sim.connected_graph.get_all_ops().values()
        if op.type == "BatchNormalization"
    )
    constants = _get_all_constants_ir(sim._model.graph)
    scale = sim._get_statistical_bias_scale(bn_op, constants)

    fp16_tiny = float(np.finfo(np.float16).tiny)
    assert scale >= fp16_tiny
    # fp16 cast round-trips without underflow
    assert np.float16(scale) > np.float16(0.0)


def _set_underflowing_scales(
    sim: QuantizationSimModel, gemm_op: Op
) -> tuple[QcQuantizeOp, QcQuantizeOp, float]:
    """Force input_scale * weight_scale < fp16.tiny on ``gemm_op`` so the
    fp16-export bias-scale underflow guard is exercised."""
    weight, _ = sim._get_weight_and_bias(gemm_op)
    input_qtzr: QcQuantizeOp = sim._get_enabled_quantizer(gemm_op.inputs[0].name)
    weight_qtzr: QcQuantizeOp = sim.qc_quantize_op_dict[weight.name]

    input_enc = input_qtzr.get_encodings()[0]
    small_input_scale: float = 1e-3
    input_enc.delta = small_input_scale
    input_enc.min = input_enc.offset * small_input_scale
    input_enc.max = input_enc.min + (2**input_qtzr.bitwidth - 1) * small_input_scale
    input_qtzr.load_encodings([input_enc])

    weight_encs = weight_qtzr.get_encodings()
    tiny_weight_scale: float = 1e-8
    for enc in weight_encs:
        enc.delta = tiny_weight_scale
        enc.min = -(2 ** (weight_qtzr.bitwidth - 1)) * tiny_weight_scale
        enc.max = (2 ** (weight_qtzr.bitwidth - 1) - 1) * tiny_weight_scale
        enc.offset = -(2 ** (weight_qtzr.bitwidth - 1))
    weight_qtzr.load_encodings(weight_encs)

    return input_qtzr, weight_qtzr, tiny_weight_scale


def test_analytic_bias_underflow_bumps_weight_scale_at_calibration() -> None:
    """
    Regression: when the bias will be exported with an fp16 ``y_scale`` and
    ``input_scale * weight_scale`` underflows ``fp16.tiny``,
    ``_adjust_weight_scales_against_overflow`` bumps ``weight_scale`` per
    output channel so the product clears the floor. This preserves the
    ``bias_scale = input_scale * weight_scale`` fusion invariant and keeps
    sim and exported QDQ in agreement (the bump is applied to the sim's
    weight quantizer, not just to the exported encoding).
    """
    np.random.seed(0)
    model = standalone_gemm(in_channels=4, out_channels=4)
    sim = QuantizationSimModel(model)
    dummy_input: Dict[str, np.ndarray] = {
        "input": np.random.randn(1, 4).astype(np.float32)
    }
    sim.compute_encodings([dummy_input])

    gemm_op: Op = next(
        op for op in sim.connected_graph.get_all_ops().values() if op.type == "Gemm"
    )
    _, bias = sim._get_weight_and_bias(gemm_op)
    input_qtzr, weight_qtzr, tiny_weight_scale = _set_underflowing_scales(sim, gemm_op)
    sim.activation_dtypes[bias.name] = np.float16
    fp16_tiny: float = float(np.finfo(np.float16).tiny)

    sim._adjust_weight_scales_against_overflow()

    post_input_scale: np.ndarray = input_qtzr._get_scale()
    post_weight_scale: np.ndarray = weight_qtzr._get_scale()
    assert np.all(post_weight_scale >= tiny_weight_scale)
    # Fusion invariant preserved: bias_scale = input_scale * weight_scale
    post_bias_scale: np.ndarray = post_input_scale * post_weight_scale
    assert np.all(post_bias_scale >= fp16_tiny)
    assert np.all(post_bias_scale.astype(np.float16) > np.float16(0.0))


def test_adjust_weight_scales_skips_fp16_floor_when_bias_is_fp32() -> None:
    """
    ``_adjust_weight_scales_against_overflow`` stage 4 is a no-op when the
    bias exports at fp32 (or any dtype whose ``tiny`` is smaller than
    ``_INT32_MINIMUM_SCALE``). Stages 1-3 may still adjust weight_scale for
    their own reasons, but stage 4 must NOT push it further to satisfy the
    fp16 floor.

    Test strategy: run the guard once with the bias tagged fp16 and once
    with it tagged fp32. The fp16 run should end at ``sx * sw >= fp16.tiny``;
    the fp32 run should end below the floor (stage 4 skipped).
    """
    np.random.seed(0)
    fp16_tiny: float = float(np.finfo(np.float16).tiny)

    def _run(bias_dtype: np.dtype) -> np.ndarray:
        model = standalone_gemm(in_channels=4, out_channels=4)
        sim = QuantizationSimModel(model)
        dummy_input: Dict[str, np.ndarray] = {
            "input": np.random.randn(1, 4).astype(np.float32)
        }
        sim.compute_encodings([dummy_input])
        gemm_op: Op = next(
            op for op in sim.connected_graph.get_all_ops().values() if op.type == "Gemm"
        )
        _, bias = sim._get_weight_and_bias(gemm_op)
        input_qtzr, weight_qtzr, _ = _set_underflowing_scales(sim, gemm_op)
        sim.activation_dtypes[bias.name] = bias_dtype
        sim._adjust_weight_scales_against_overflow()
        return input_qtzr._get_scale() * weight_qtzr._get_scale()

    # fp32 bias: stage 4 skipped, so bias_scale stays below fp16.tiny.
    assert np.all(_run(np.float32) < fp16_tiny)
    # fp16 bias: stage 4 fires and lifts bias_scale to >= fp16.tiny.
    assert np.all(_run(np.float16) >= fp16_tiny)


def test_analytic_bias_underflow_raises_when_input_scale_underflows() -> None:
    """
    When input_scale itself is below fp16.tiny, no weight_scale bump can
    produce a bias_scale that survives fp16 export. Stage 4 (in
    ``_adjust_weight_scales_against_overflow``) silently skips this case
    to avoid disrupting non-export flows, but ``_concretize_int32_bias_quantizers``
    must raise instead of silently emitting a broken graph.
    """
    np.random.seed(0)
    model = standalone_gemm(in_channels=4, out_channels=4)
    sim = QuantizationSimModel(model)
    dummy_input: Dict[str, np.ndarray] = {
        "input": np.random.randn(1, 4).astype(np.float32)
    }
    sim.compute_encodings([dummy_input])

    gemm_op: Op = next(
        op for op in sim.connected_graph.get_all_ops().values() if op.type == "Gemm"
    )
    _, bias = sim._get_weight_and_bias(gemm_op)
    input_qtzr: QcQuantizeOp = sim._get_enabled_quantizer(gemm_op.inputs[0].name)

    input_enc = input_qtzr.get_encodings()[0]
    tiny_input_scale: float = 1e-12  # below np.finfo(np.float16).tiny (~6.1e-5)
    input_enc.delta = tiny_input_scale
    input_enc.min = input_enc.offset * tiny_input_scale
    input_enc.max = input_enc.min + (2**input_qtzr.bitwidth - 1) * tiny_input_scale
    input_qtzr.load_encodings([input_enc])

    sim.activation_dtypes[bias.name] = np.float16

    with pytest.raises(RuntimeError, match="input_scale"):
        with sim._concretize_int32_bias_quantizers():
            pass


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Exporting fp32 y_scale for a Q/DQ pair whose tensor is fp16 requires "
        "ONNX opset 23 Q/DQ kernels. As of ORT 1.23.2 the CPUExecutionProvider "
        "has no opset-23 Q/DQ kernels, so the exported model fails to load. "
        "When ORT ships those kernels (and the HTP converter accepts them), "
        "export can drop the fp16 y_scale path entirely and this test should "
        "start passing — remove ``_get_bias_scale_floor`` and this xfail."
    ),
)
def test_fp16_bias_export_uses_fp32_scale():
    """Sentinel for the "always export fp32 bias scales" migration.

    Builds a Gemm with fp16-tagged bias and asserts the exported ``y_scale`` is
    fp32 (not fp16). Fails today because we still emit fp16 y_scales in the
    fp16 export path — the floor logic in ``_get_bias_scale_floor`` is the
    workaround. When we can drop that workaround, this test flips green.
    """
    np.random.seed(0)
    model = standalone_gemm(in_channels=4, out_channels=4)
    sim = QuantizationSimModel(model)
    dummy_input = {"input": np.random.randn(1, 4).astype(np.float32)}
    sim.compute_encodings([dummy_input])

    gemm_op = next(
        op for op in sim.connected_graph.get_all_ops().values() if op.type == "Gemm"
    )
    _, bias = sim._get_weight_and_bias(gemm_op)
    sim.activation_dtypes[bias.name] = np.float16

    with tempfile.TemporaryDirectory() as tmp:
        sim.export(tmp, "model", export_int32_bias=True, encoding_version="2.0.0")
        with open(os.path.join(tmp, "model.encodings")) as f:
            encodings = json.load(f)

    bias_enc = next(enc for enc in encodings["encodings"] if enc["name"] == bias.name)
    exported_scale_dtype = np.array(bias_enc["y_scale"]).dtype
    assert exported_scale_dtype == np.float32, (
        f"expected fp32 bias y_scale for fp16-tagged bias, got {exported_scale_dtype}"
    )


@pytest.mark.parametrize("constant_bias", [False, True])
def test_export_matmul_add_int32_bias(constant_bias):
    """
    Given: MatMul -> Add where the bias is an initializer or a Constant node
    When: export() with int32 bias
    Then: bias encoding is exported with scale input_scale * weight_scale
    """
    model = models_for_tests.matmul_bias_add_model()
    if constant_bias:
        bias_init = next(t for t in model.graph.initializer if t.name == "add.bias")
        bias = copy.deepcopy(bias_init)
        model.graph.initializer.remove(bias_init)
        model.graph.node.insert(
            0,
            onnx.helper.make_node(
                "Constant", [], ["add.bias"], value=bias, name="add_bias_const"
            ),
        )

    quantsim_config = {
        "defaults": {
            "ops": {"is_output_quantized": "True"},
            "params": {"is_quantized": "True", "is_symmetric": "True"},
        },
        "params": {"bias": {"is_quantized": "False"}},
        "op_type": {},
        "supergroup_pass_list": ["MatmulAdd"],
        "supergroups": [],
        "model_input": {"is_input_quantized": "True"},
        "model_output": {"is_output_quantized": "True"},
    }
    with tempfile.TemporaryDirectory() as tmp:
        config_file = os.path.join(tmp, "quantsim_config.json")
        with open(config_file, "w") as f:
            json.dump(quantsim_config, f)
        sim = QuantizationSimModel(model, config_file=config_file)

        with aimet_onnx.compute_encodings(sim):
            sim.session.run(None, {"input": np.random.randn(10, 10).astype(np.float32)})

        sim.export(tmp, "model", export_int32_bias=True, encoding_version="2.0.0")
        with open(os.path.join(tmp, "model.encodings")) as f:
            encodings = json.load(f)

    bias_enc = next(
        (enc for enc in encodings["encodings"] if enc["name"] == "add.bias"), None
    )
    assert bias_enc is not None
    expected = np.array(
        sim.qc_quantize_op_dict["matmul.weight"].export_encodings("2.0.0")["y_scale"]
    ) * np.array(sim.qc_quantize_op_dict["input"].export_encodings("2.0.0")["y_scale"])
    assert np.allclose(bias_enc["y_scale"], expected)


def _parse_type(type_str: str) -> tuple[str, int]:
    if type_str.startswith("int"):
        return "int", int(type_str[3:])
    if type_str.startswith("uint"):
        return "uint", int(type_str[4:])
    if type_str.startswith("float"):
        return "float", int(type_str[5:])
    raise RuntimeError


@pytest.mark.parallel
@pytest.mark.skip_on_windows_arm64(
    "Test flaky on Windows ARM64 - debug and fix the root cause before re-enabling on this platform"
)
@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("prequantize_constants", [False, True])
@pytest.mark.parametrize("export_int32_bias_encodings", [False, True])
@pytest.mark.parametrize(
    "param_dtype, activation_dtype",
    [
        ("int4", "uint16"),
        ("int4", "float16"),
        ("int8", "uint8"),
        ("int8", "uint16"),
        ("float16", "float16"),
    ],
)
@pytest.mark.parametrize(
    "model_factory, tolerance",
    [
        (partial(single_residual_model, opset_version=21), 1),
        (partial(transposed_conv_model, opset_version=21), 2),
        # normalization layers tolerance rationale:
        #   * off-by-one in input/output qtzn respectively
        #   * No off-by-one in weight qtzn; weights are exported spot-on
        (partial(standalone_batchnorm, (1, 8, 2048, 4)), 2),
        (partial(standalone_batchnorm_constants, (1, 8, 2048, 4)), 2),
        (partial(standalone_instancenorm, (1, 32, 2048)), 2),
        (partial(standalone_layernorm, (1, 2048, 32)), 2),
    ],
)
def test_to_onnx_qdq(
    model_factory,
    tolerance: int,
    param_dtype: str,
    activation_dtype: str,
    export_int32_bias_encodings: bool,
    prequantize_constants: bool,
    seed: int,
):
    ort.set_seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    model = model_factory()
    input_names = [inp.name for inp in getattr(model, "model", model).graph.input]
    output_names = [out.name for out in getattr(model, "model", model).graph.output]

    param_kind, param_bw = _parse_type(param_dtype)
    activation_kind, activation_bw = _parse_type(activation_dtype)
    sim = QuantizationSimModel(
        model,
        param_type=param_dtype.removeprefix("u"),
        activation_type=activation_dtype.removeprefix("u"),
        config_file="htp_v81",
    )

    input_shape = tuple(
        dim.dim_value
        for dim in sim.model.model.graph.input[0].type.tensor_type.shape.dim
    )
    input = np.random.randn(*input_shape).astype(np.float32)

    """
    When: Create a pure onnx model with sim.to_onnx_qdq()
    """
    sim.compute_encodings([{"input": input}])

    if export_int32_bias_encodings:
        # FIXME: Need extra tolerance due to numerical instability of AIMET int32 bias qdq.
        tolerance += 1

    (out_sim,) = sim.session.run(None, {"input": input})

    onnx_qdq_model = sim.to_onnx_qdq(
        export_int32_bias=export_int32_bias_encodings,
        prequantize_constants=prequantize_constants,
    )

    """
    Then: Exported model should have producer metadata property with aimet-onnx version
    """
    (prop,) = onnx_qdq_model.metadata_props
    assert prop.key == "producer"
    assert prop.value == f"aimet-onnx {aimet_onnx.__version__}"

    """
    Then: Exported model should preserve the original I/O names
    """
    assert input_names == [inp.name for inp in onnx_qdq_model.graph.input]
    assert output_names == [out.name for out in onnx_qdq_model.graph.output]

    """
    Then: Onnx QDQ model should contain as many DequantizeLinear as the number of of ENABLED QcQuantizers
    """
    dq_nodes = [
        node for node in onnx_qdq_model.graph.node if node.op_type == "DequantizeLinear"
    ]

    with (
        sim._concretize_int32_bias_quantizers()
        if export_int32_bias_encodings
        else contextlib.nullcontext(),
    ):
        tensor_quantizers = [
            sim._get_enabled_quantizer(tensor)
            for tensor in sim.connected_graph.get_all_products()
        ]
        expected_quantizers = [
            q
            for q in tensor_quantizers
            if q and (q.data_type == QuantizationDataType.int or q.bitwidth < 16)
        ]

    assert len(dq_nodes) == len(expected_quantizers)

    # NOTE: Should disable all ORT graph optimization to circumvent known bugs
    # in CPUExecutionProvider operator fusing.
    # ORT CPUExecutionProvider produces corrupted output after fusing pattern A to B:
    #
    # A:
    #   x -----> QuantizeLinear -> DequantizeLinear -+
    #   W -----> QuantizeLinear -> DequantizeLinear -+-> Conv
    #   b_int32 -----------------> DequantizeLinear -+
    #
    # B:
    #   x -----> QuantizeLinear -+
    #   W -----> QuantizeLinear -+---------------------> QLinearConv
    #   b_int32 -----------------+
    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL

    """
    Then: Output of the pure onnx model should be equal to that of sim.session
    """
    if activation_kind in ("uint", "int"):
        # Allow off-by-N error
        atol = tolerance * sim.qc_quantize_op_dict["output"].get_encodings()[0].delta
    else:
        # Allow off-by-3 error, using float16.eps as a pseudo-scale
        atol = 3 * np.finfo(np.float16).eps

    rtol = 1e-3 * tolerance
    sess = ort.InferenceSession(
        onnx_qdq_model.SerializeToString(), sess_options=sess_options
    )
    (out_onnx_qdq,) = sess.run(None, {"input": input})
    assert np.allclose(out_sim, out_onnx_qdq, atol=atol, rtol=rtol)


def test_encoding_propagation_with_pad_op():
    """
    Given: Model with zero-pad Op
    When: Call sim.to_onnx_qdq()
    Then: Pad op's first input encoding is propagated to output
    """
    ort.set_seed(0)
    np.random.seed(0)
    torch.manual_seed(0)

    model = models_for_tests.model_with_zero_pad()
    sim = QuantizationSimModel(model)
    sim.compute_encodings([make_dummy_input(model)])
    qdq_model = sim.to_onnx_qdq()

    name_to_init = {init.name: init for init in qdq_model.graph.initializer}
    input_q = next(
        iter(node for node in qdq_model.graph.node if node.input[0] == "input")
    )
    assert input_q.op_type == "QuantizeLinear"
    output_q = next(
        iter(node for node in qdq_model.graph.node if node.input[0] == "pad_output")
    )
    assert output_q.op_type == "QuantizeLinear"
    input_scale_name = input_q.input[1]
    output_scale_name = output_q.input[1]

    input_scale = onnx.numpy_helper.to_array(name_to_init[input_scale_name])
    output_scale = onnx.numpy_helper.to_array(name_to_init[output_scale_name])
    assert np.array_equal(input_scale, output_scale)
    """
    When: Run the QDQ model
    Then: Output matches quantsim output
    """
    dummy_input = make_dummy_input(model)
    sim_out = sim.session.run(None, dummy_input)
    qdq_sess = ort.InferenceSession(
        qdq_model.SerializeToString(), sess_options=_disable_ort_optimization()
    )
    qdq_out = qdq_sess.run(None, dummy_input)
    assert np.allclose(sim_out[0], qdq_out[0])


def _disable_ort_optimization():
    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return sess_options


def _run_model(model, inputs):
    sess = ort.InferenceSession(
        model.SerializeToString(), sess_options=_disable_ort_optimization()
    )
    return sess.run(None, inputs)


def _export_encodings(sim, tmp_dir, encoding_version):
    sim.export(tmp_dir, "model", encoding_version=encoding_version)
    with open(os.path.join(tmp_dir, "model.encodings")) as f:
        return json.load(f)


def _qdq_signature(model):
    """
    The Q/DQ grid applied to each quantized tensor, keyed by its name in the original graph.

    Node and initializer names are excluded deliberately: the two exporters spell the
    intermediate tensor of a chain differently, which is cosmetic and is covered by
    test_encodings_to_onnx_qdq_preserves_output_names. Everything that decides numerics --
    op types, axis, block_size, scale and zero-point values -- is compared.

    A chain is keyed on the QuantizeLinear's input rather than the DequantizeLinear's,
    because the latter is the intermediate tensor whose name differs between exporters.
    """
    initializers = {i.name: i for i in model.graph.initializer}
    consumers = {i: node for node in model.graph.node for i in node.input}

    # A quantized graph output is renamed so the chain's tail keeps the original name and the
    # tensor feeding the chain takes a suffixed one, which the exporters spell differently
    # (_qdq vs _updated). Map those back, so the two graphs agree on the key.
    graph_outputs = sorted((o.name for o in model.graph.output), key=len, reverse=True)

    def canonical(name):
        for output in graph_outputs:
            if name.startswith(output) and name[len(output) :].startswith("_"):
                return output
        return name

    def grid(node):
        return (
            node.op_type,
            get_node_attribute(node, "axis"),
            get_node_attribute(node, "block_size"),
            *(
                onnx.numpy_helper.to_array(initializers[name]).tolist()
                for name in node.input[1:]
                if name in initializers
            ),
        )

    signature = {}
    for node in model.graph.node:
        if node.op_type == "QuantizeLinear":
            dq = consumers.get(node.output[0])
            signature[canonical(node.input[0])] = (
                grid(node),
                grid(dq)
                if dq is not None and dq.op_type == "DequantizeLinear"
                else None,
            )
        elif node.op_type == "DequantizeLinear" and node.input[0] in initializers:
            # int32 bias, which is emitted as a bare DequantizeLinear with no Q ahead of it
            signature.setdefault(canonical(node.input[0]), (None, grid(node)))
    return signature


def _set_float16(sim, names):
    for name in names:
        qtzr = sim.qc_quantize_op_dict[name]
        qtzr.data_type = QuantizationDataType.float
        qtzr.bitwidth = 16
        qtzr.enabled = True


@pytest.mark.parametrize("encoding_version", ["0.6.1", "1.0.0", "2.0.0", "2.1.0"])
@pytest.mark.parametrize(
    "param_dtype, activation_dtype, config_file",
    [
        ("int8", "uint8", "htp_v81"),
        ("int4", "uint16", "htp_v81"),
        # Per-channel, whose axis is stored only in 2.0.0 and must be recovered from the
        # model for the other versions
        pytest.param(
            "int8",
            "uint8",
            get_path_for_per_channel_config(),
            id="int8-uint8-per_channel",
        ),
    ],
)
def test_encodings_to_onnx_qdq(
    tmp_dir, encoding_version, param_dtype, activation_dtype, config_file
):
    """
    Given: A model and the encodings exported from a calibrated sim
    When: The encodings are converted to QDQ without a sim
    Then: The result is equivalent to sim.to_onnx_qdq()
    """
    np.random.seed(0)
    torch.manual_seed(0)
    model = single_residual_model(opset_version=21)
    sim = QuantizationSimModel(
        model,
        param_type=param_dtype,
        activation_type=activation_dtype.removeprefix("u"),
        config_file=config_file,
    )
    input = np.random.randn(1, 3, 32, 32).astype(np.float32)
    sim.compute_encodings([{"input": input}])

    encodings = _export_encodings(sim, tmp_dir, encoding_version)

    # export() enables int32 bias encodings for 2.0.0, so the golden must match
    export_int32_bias = encoding_version in ("2.0.0", "2.1.0")
    expected = sim.to_onnx_qdq(export_int32_bias=export_int32_bias)

    qdq_model = encodings_to_onnx_qdq(model, encodings)

    onnx.checker.check_model(qdq_model)

    """
    Then: The same tensors are quantized the same way, and the outputs agree exactly
    """
    assert _qdq_signature(qdq_model) == _qdq_signature(expected)

    (out_expected,) = _run_model(expected, {"input": input})
    (out_actual,) = _run_model(qdq_model, {"input": input})
    assert np.array_equal(out_expected, out_actual)


def test_encodings_to_onnx_qdq_concat_requantize_pairs(tmp_dir):
    """
    Given:
        -> Sigmoid -+------> Concat ->
                    +-> Add --^
        where Sigmoid's own encoding differs from Concat output's encoding, but
        Add's already matches it.
    When: The exported encodings are converted to QDQ with encodings_to_onnx_qdq(),
          with no sim involved
    Then: Sigmoid's path into Concat gets an extra back-to-back requantize Q/DQ pair
          sharing Concat output's scale, while Add's path -- whose encoding already
          matches -- gets none.
    """
    model = sigmoid_add_concat_model()
    dummy_input = make_dummy_input(model)

    sim = QuantizationSimModel(model, dummy_input=dummy_input)
    sim.compute_encodings([dummy_input])

    enc_branch1 = sim.qc_quantize_op_dict["sigmoid_out"].get_encodings()[0]
    enc_branch2 = sim.qc_quantize_op_dict["add_out"].get_encodings()[0]
    enc_concat_out = sim.qc_quantize_op_dict["out"].get_encodings()[0]
    assert (enc_branch1.delta, enc_branch1.offset) != (
        enc_concat_out.delta,
        enc_concat_out.offset,
    )
    assert (enc_branch2.delta, enc_branch2.offset) == (
        enc_concat_out.delta,
        enc_concat_out.offset,
    )

    encodings = _export_encodings(sim, tmp_dir, "2.0.0")
    qdq_model = encodings_to_onnx_qdq(model, encodings)
    onnx.checker.check_model(qdq_model)

    concat_node = next(
        node for node in qdq_model.graph.node if node.op_type == "Concat"
    )
    concat_in0_producer, concat_in1_producer = (
        next(node for node in qdq_model.graph.node if inp in node.output)
        for inp in concat_node.input
    )
    concat_output_q = next(
        node for node in qdq_model.graph.node if concat_node.output[0] in node.input
    )
    name_to_init = {init.name: init for init in qdq_model.graph.initializer}

    def scale_value(node):
        return onnx.numpy_helper.to_array(name_to_init[node.input[1]])

    """
    Then: sigmoid's path into Concat goes through an *extra* requantize Q/DQ pair
    (sharing concat_out's scale) on top of its own Q/DQ pair
    """
    assert concat_in0_producer.op_type == "DequantizeLinear"
    requantize_q = next(
        node
        for node in qdq_model.graph.node
        if concat_in0_producer.input[0] in node.output
    )
    assert requantize_q.op_type == "QuantizeLinear"
    assert np.array_equal(scale_value(requantize_q), scale_value(concat_output_q))
    own_dq = next(
        node for node in qdq_model.graph.node if requantize_q.input[0] in node.output
    )
    assert own_dq.op_type == "DequantizeLinear"
    assert not np.array_equal(scale_value(own_dq), scale_value(requantize_q))

    """
    Then: Add's path into Concat is just its own single Q/DQ pair -- no extra
    requantize pair, since its encoding already matches concat_out's
    """
    assert concat_in1_producer.op_type == "DequantizeLinear"
    assert np.array_equal(
        scale_value(concat_in1_producer), scale_value(concat_output_q)
    )


def test_from_onnx_qdq_concat_requantize_pairs():
    """
    Given:
        -> Sigmoid -+------> Concat ->
                    +-> Add --^
        where Sigmoid's own encoding differs from Concat output's encoding, but
        Add's already matches it, so to_onnx_qdq() exports a back-to-back
        requantize Q/DQ pair on Sigmoid's path into Concat.
    When: A sim is created from that QDQ model with from_onnx_qdq()
    Then: Sigmoid's own encoding is recovered rather than clobbered by Concat
          output's encoding, and the new sim matches the original exactly --
          i.e. RemoveRequantizePairsPass correctly inverts InsertRequantizePairsPass.
    """
    model = sigmoid_add_concat_model()
    dummy_input = make_dummy_input(model)

    sim = QuantizationSimModel(model, dummy_input=dummy_input)
    sim.compute_encodings([dummy_input])

    enc_branch1 = sim.qc_quantize_op_dict["sigmoid_out"].get_encodings()[0]
    enc_concat_out = sim.qc_quantize_op_dict["out"].get_encodings()[0]
    assert (enc_branch1.delta, enc_branch1.offset) != (
        enc_concat_out.delta,
        enc_concat_out.offset,
    )

    qdq_model = sim.to_onnx_qdq()

    """
    Then: the exported model indeed contains the back-to-back requantize pair
    """
    assert sum(1 for n in qdq_model.graph.node if n.op_type == "QuantizeLinear") == 5

    sim_2 = QuantizationSimModel.from_onnx_qdq(qdq_model, strict=True)
    _assert_sim_equal(sim, sim_2)

    enc_branch1_2 = sim_2.qc_quantize_op_dict["sigmoid_out"].get_encodings()[0]
    enc_concat_out_2 = sim_2.qc_quantize_op_dict["out"].get_encodings()[0]
    assert (enc_branch1_2.delta, enc_branch1_2.offset) != (
        enc_concat_out_2.delta,
        enc_concat_out_2.offset,
    )

    (out,) = sim.session.run(None, dummy_input)
    (out2,) = sim_2.session.run(None, dummy_input)
    assert np.array_equal(out, out2)


@pytest.mark.parametrize("dtype", ["int4", "uint4", "int8", "uint8", "int16", "uint16"])
@pytest.mark.parametrize("zero_point", [0, 1, 2])
def test_encodings_to_onnx_qdq_prequantize_halfway_constants(dtype, zero_point):
    """
    Given: Halfway weights and an asymmetric integer encoding
    When: Constants are prequantized instead of emitting QuantizeLinear
    Then: Rounding, zero-point addition and clipping agree with ONNX Q/DQ
    """
    weights = np.array([-65536, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 65536], np.float32)
    model = make_model(
        onnx.helper.make_graph(
            [onnx.helper.make_node("MatMul", ["input", "w"], ["output"])],
            "halfway_constants",
            [
                onnx.helper.make_tensor_value_info(
                    "input", onnx.TensorProto.FLOAT, [8, 8]
                )
            ],
            [
                onnx.helper.make_tensor_value_info(
                    "output", onnx.TensorProto.FLOAT, [8, 1]
                )
            ],
            [onnx.numpy_helper.from_array(weights.reshape(8, 1), name="w")],
        ),
        opset_imports=[onnx.helper.make_opsetid("", 21)],
    )
    encodings = {
        "version": "2.0.0",
        "encodings": [
            {
                "name": "w",
                "output_dtype": dtype,
                "y_scale": 1.0,
                "y_zero_point": zero_point,
            }
        ],
    }
    limits = (
        ml_dtypes.iinfo(getattr(ml_dtypes, dtype)) if "4" in dtype else np.iinfo(dtype)
    )
    # Nearest-even rounding of the quotient, before adding the zero point.
    codes = (np.array([-65536, -2, -2, 0, 0, 2, 2, 65536]) + zero_point).clip(
        limits.min, limits.max
    )
    expected = (codes - zero_point).astype(np.float32).reshape(8, 1)
    inputs = {"input": np.eye(8, dtype=np.float32)}
    for prequantize_constants in (False, True):
        qdq_model = encodings_to_onnx_qdq(
            model, encodings, prequantize_constants=prequantize_constants
        )
        onnx.checker.check_model(qdq_model, full_check=True)
        (actual,) = _run_model(qdq_model, inputs)
        assert np.array_equal(actual, expected)
        if prequantize_constants:
            quantized = next(i for i in qdq_model.graph.initializer if i.name == "w_q")
            assert np.array_equal(
                onnx.numpy_helper.to_array(quantized), codes.reshape(8, 1)
            )


@pytest.mark.parametrize("encoding_version", ["0.6.1", "1.0.0", "2.0.0", "2.1.0"])
def test_encodings_to_onnx_qdq_round_trip(tmp_dir, encoding_version):
    """
    Given: A model and its encodings
    When: They are converted to QDQ and the encodings read back out of the graph
    Then: Every input encoding is recovered, i.e. the conversion is lossless
    """
    np.random.seed(0)
    torch.manual_seed(0)
    model = single_residual_model(opset_version=21)
    sim = QuantizationSimModel(model, config_file="htp_v81")
    sim.compute_encodings([{"input": np.random.randn(1, 3, 32, 32).astype(np.float32)}])

    encodings = _export_encodings(sim, tmp_dir, encoding_version)
    # int32 bias encodings, which only a 2.0.0 export carries, are not emitted as Q/DQ by
    # either exporter -- sim.to_onnx_qdq(export_int32_bias=True) does not round-trip them
    # either -- so they cannot be read back out of the graph.
    int32_names = set()
    if encoding_version in ("2.0.0", "2.1.0"):
        expected_names = {e["name"] for e in encodings["encodings"]}
        int32_names = {
            e["name"]
            for e in encodings["encodings"]
            if e.get("output_dtype") == "int32"
        }
    else:
        expected_names = {
            e if isinstance(e, str) else e["name"]
            for section in ("param_encodings", "activation_encodings")
            for e in encodings[section]
        }

    qdq_model = encodings_to_onnx_qdq(model, encodings)
    recovered = {e["name"] for e in _remove_onnx_qdq_nodes(qdq_model)}

    assert expected_names - recovered <= int32_names


def _square_matmul_model(opset_version=21):
    """MatMul with a square weight, so the channel axis is ambiguous from shape alone."""
    np.random.seed(0)
    torch.manual_seed(0)
    weight = (np.random.randn(6, 6) * 0.1).astype(np.float32)
    graph = onnx.helper.make_graph(
        [
            onnx.helper.make_node("MatMul", ["input", "w"], ["mm"]),
            onnx.helper.make_node("Relu", ["mm"], ["output"]),
        ],
        "square_matmul",
        [onnx.helper.make_tensor_value_info("input", onnx.TensorProto.FLOAT, [1, 6])],
        [onnx.helper.make_tensor_value_info("output", onnx.TensorProto.FLOAT, [1, 6])],
        [onnx.numpy_helper.from_array(weight, name="w")],
    )
    model = onnx.helper.make_model(
        graph, opset_imports=[onnx.helper.make_opsetid("", opset_version)]
    )
    model.ir_version = 10
    onnx.checker.check_model(model)
    return model


def test_encodings_to_onnx_qdq_ambiguous_axis(tmp_dir):
    """
    Given: A per-channel weight whose shape is square, so the channel axis cannot be
           recovered from the number of scales alone
    When: Converted from 1.0.0 encodings, which do not store an axis
    Then: The axis is taken from AIMET's own rule via ConnectedGraph and matches
          sim.to_onnx_qdq()

    Kept separate from test_encodings_to_onnx_qdq because the square weight is the point:
    it is the only case where the number of scales cannot identify the axis, so the
    ConnectedGraph fallback is what is under test. The nodes are unnamed, which
    ConnectedGraph must not merge into one op.
    """
    model = _square_matmul_model()
    sim = QuantizationSimModel(model, config_file=get_path_for_per_channel_config())
    assert all(not node.name for node in model.graph.node)
    input = np.random.randn(1, 6).astype(np.float32)
    sim.compute_encodings([{"input": input}])

    encodings = _export_encodings(sim, tmp_dir, "1.0.0")
    expected = sim.to_onnx_qdq()
    qdq_model = encodings_to_onnx_qdq(model, encodings)

    assert _qdq_signature(qdq_model) == _qdq_signature(expected)

    (out_expected,) = _run_model(expected, {"input": input})
    (out_actual,) = _run_model(qdq_model, {"input": input})
    assert np.array_equal(out_expected, out_actual)


@pytest.mark.parametrize("fuse_supergroups", [True, False])
def test_model_not_modified(fuse_supergroups):
    """
    Given: A model with unnamed nodes
    When: A sim is built from it
    Then: The model is left unchanged, and the sim does not share it
    """
    model = _square_matmul_model()
    expected = copy.deepcopy(model)
    with patch_fuse_supergroups(fuse_supergroups):
        sim = QuantizationSimModel(model, config_file=get_path_for_per_channel_config())

    assert model == expected
    assert sim.model.model is not model

    """
    Then: The connected graph shares the weights of the sim's model, not of the given one
    """
    (matmul,) = (
        op for op in sim.connected_graph.get_all_ops().values() if op.type == "MatMul"
    )
    ((weight, _),) = matmul.parameters.values()
    owner_weight = sim.ir_model.graph.initializers[weight.value.name]
    assert weight.value.const_value is owner_weight.const_value


def test_encodings_to_onnx_qdq_blockwise(tmp_dir):
    """
    Given: Blockwise encodings, whose 2.0.0 form carries a 2-D scale and reports the block
           axis rather than the channel axis
    When: Converted to QDQ
    Then: They are accepted (not mistaken for a malformed per-channel encoding) and produce
          the same Q/DQ nodes as sim.to_onnx_qdq()

    The graphs are compared structurally rather than by running them: onnxruntime rejects
    blockwise QuantizeLinear from either exporter, because the scale is not broadcast to the
    input's shape ("x_scale and x must have the same shape despite the quantize axis for
    blocked quantization"). That is a pre-existing AIMET export issue, reproducible with
    sim.to_onnx_qdq() alone, so it is not asserted on here.
    """
    np.random.seed(0)
    torch.manual_seed(0)
    model = single_residual_model(opset_version=21)
    sim = QuantizationSimModel(model, param_type="int4", config_file="htp_v81")
    set_blockwise_quantization_for_weights(
        sim, op_types=("Conv",), bitwidth=4, symmetric=True, block_size=3
    )
    input = np.random.randn(1, 3, 32, 32).astype(np.float32)
    sim.compute_encodings([{"input": input}])

    encodings = _export_encodings(sim, tmp_dir, "2.0.0")
    assert any(e.get("block_size") for e in encodings["encodings"]), (
        "expected at least one blockwise encoding"
    )

    expected = sim.to_onnx_qdq(export_int32_bias=True)
    qdq_model = encodings_to_onnx_qdq(model, encodings)
    onnx.checker.check_model(qdq_model)

    signature = _qdq_signature(qdq_model)
    assert signature == _qdq_signature(expected)
    assert any(q is not None and q[2] for q, _ in signature.values()), (
        "expected at least one blockwise parameter in the emitted graph"
    )


def test_encodings_to_onnx_qdq_float_params(tmp_dir):
    """
    Given: Float16 parameter encodings
    When: Converted to QDQ
    Then: They are omitted with a warning, since float16 is not a quantized data type, and
          the parameter keeps its original value
    """
    np.random.seed(0)
    torch.manual_seed(0)
    model = single_residual_model(opset_version=21).model
    sim = QuantizationSimModel(model, config_file="htp_v81")
    param_names = [name for name in sim.qc_quantize_op_dict if name in sim.param_names]
    _set_float16(sim, param_names[:1])
    sim.compute_encodings([{"input": np.random.randn(1, 3, 32, 32).astype(np.float32)}])

    original = {
        init.name: onnx.numpy_helper.to_array(init) for init in model.graph.initializer
    }
    encodings = _export_encodings(sim, tmp_dir, "1.0.0")
    with pytest.warns(
        DeprecationWarning, match="no more considered a quantized data type"
    ):
        qdq_model = encodings_to_onnx_qdq(model, encodings)

    emitted = {
        init.name: onnx.numpy_helper.to_array(init)
        for init in qdq_model.graph.initializer
    }
    name = param_names[0]
    assert np.array_equal(emitted[name], original[name])
    assert not any(
        node.input[0] == name
        for node in qdq_model.graph.node
        if node.op_type in ("QuantizeLinear", "DequantizeLinear")
    )

    """
    Then: The input model is not modified in place
    """
    first = model.graph.initializer[0]
    assert np.array_equal(onnx.numpy_helper.to_array(first), original[first.name])


def test_encodings_to_onnx_qdq_float_activations(tmp_dir):
    """
    Given: Float16 activation encodings, which onnx QDQ has no representation for because
           onnx::QuantizeLinear only emits integer output types
    When: Converted to QDQ
    Then: They are omitted with a warning, and the result matches sim.to_onnx_qdq(), which
          omits them too -- the output stays a graph to_onnx_qdq() could have produced
    """
    np.random.seed(0)
    torch.manual_seed(0)
    model = single_residual_model(opset_version=21).model
    sim = QuantizationSimModel(model, config_file="htp_v81")
    activations = [
        name for name in sim.qc_quantize_op_dict if name not in sim.param_names
    ]
    _set_float16(sim, activations)
    input = np.random.randn(1, 3, 32, 32).astype(np.float32)
    sim.compute_encodings([{"input": input}])
    encodings = _export_encodings(sim, tmp_dir, "1.0.0")

    with pytest.warns(
        DeprecationWarning, match="no more considered a quantized data type"
    ):
        qdq_model = encodings_to_onnx_qdq(model, encodings)
    onnx.checker.check_model(qdq_model)

    assert not any(node.op_type == "Cast" for node in qdq_model.graph.node)
    assert [out.name for out in qdq_model.graph.output] == [
        out.name for out in model.graph.output
    ]

    expected = sim.to_onnx_qdq()
    (out_expected,) = _run_model(expected, {"input": input})
    (out_actual,) = _run_model(qdq_model, {"input": input})
    assert np.array_equal(out_expected, out_actual)


def _float16_model(float16_body: bool, half_type=onnx.TensorProto.FLOAT16):
    """
    A float16-in, float16-out model with no value_info. Its MatMul computes in float16, or
    in float32 between Casts, as in a part with float16 recurrent state I/O. half_type
    replaces float16 throughout, e.g. with bfloat16.
    """
    tp = onnx.TensorProto
    body_type = half_type if float16_body else tp.FLOAT
    weight = np.random.default_rng(0).standard_normal((8, 8))
    nodes = [
        onnx.helper.make_node("Cast", ["x"], ["x_cast"], to=body_type, name="cast_in"),
        onnx.helper.make_node("MatMul", ["x_cast", "w"], ["mm"], name="matmul"),
        onnx.helper.make_node("Relu", ["mm"], ["relu"], name="relu"),
        onnx.helper.make_node("Cast", ["relu"], ["y"], to=half_type, name="cast_out"),
    ]
    graph = onnx.helper.make_graph(
        nodes,
        "float16_model",
        [onnx.helper.make_tensor_value_info("x", half_type, [1, 8])],
        [onnx.helper.make_tensor_value_info("y", half_type, [1, 8])],
        [
            onnx.numpy_helper.from_array(
                weight.astype(onnx.helper.tensor_dtype_to_np_dtype(body_type)), "w"
            )
        ],
    )
    return onnx.helper.make_model(
        graph, opset_imports=[onnx.helper.make_opsetid("", 17)], ir_version=9
    )


@pytest.mark.parametrize("float16_body", [False, True])
@pytest.mark.parametrize("activation_bw", [8, 16])
def test_encodings_to_onnx_qdq_float16_model(tmp_dir, float16_body, activation_bw):
    """
    Given: A model with float16 inputs and outputs, and its float16 tensors undeclared
    When: Converted to QDQ
    Then: Its float16 tensors are quantized in float16, at an opset whose QuantizeLinear
          takes float16, on the same grids as sim.to_onnx_qdq(), which raises the opset too
    """
    model = _float16_model(float16_body)
    sim = QuantizationSimModel(
        model, default_activation_bw=activation_bw, default_param_bw=8
    )
    inputs = {"x": np.random.default_rng(1).uniform(-1, 1, (1, 8)).astype(np.float16)}
    sim.compute_encodings([inputs])
    encodings = _export_encodings(sim, tmp_dir, "2.0.0")

    qdq_model = encodings_to_onnx_qdq(model, encodings)
    onnx.checker.check_model(qdq_model, full_check=True)
    assert qdq_model.opset_import[0].version >= 19
    float16_tensors = {"x", "y"} | (
        {"x_cast", "w", "mm", "relu"} if float16_body else set()
    )
    scale_types = {
        init.name.removesuffix("_scale"): init.data_type
        for init in qdq_model.graph.initializer
        if init.name.endswith("_scale")
    }
    assert scale_types and all(
        (data_type == onnx.TensorProto.FLOAT16) == (name in float16_tensors)
        for name, data_type in scale_types.items()
    )

    # Grids rather than outputs: before ORT 1.30, its CPU float16 QuantizeLinear truncates
    # rather than rounds, and the sim's weights, already on the grid, are rounded to float16
    # before it quantizes them
    expected = sim.to_onnx_qdq()
    onnx.checker.check_model(expected, full_check=True)
    assert expected.opset_import[0].version >= 19
    assert _qdq_signature(qdq_model) == _qdq_signature(expected)
    (out_actual,) = _run_model(qdq_model, inputs)
    assert out_actual.dtype == np.float16


def test_encodings_to_onnx_qdq_bfloat16_model():
    """
    Given: A bfloat16 model at an opset whose QuantizeLinear doesn't take bfloat16
    When: Converted to QDQ
    Then: Its bfloat16 tensors are quantized in bfloat16, at an opset that takes it.
          Structural only: ORT has no bfloat16 Q/DQ kernels, so the model isn't run
    """
    model = _float16_model(float16_body=True, half_type=onnx.TensorProto.BFLOAT16)
    activation = {"output_dtype": "uint8", "y_scale": 0.01, "y_zero_point": 0}
    encodings = {
        "version": "2.0.0",
        "encodings": [
            {"name": "w", "output_dtype": "int8", "y_scale": [0.02] * 8, "axis": 1},
            {"name": "x", **activation},
            {"name": "relu", **activation},
        ],
    }

    qdq_model = encodings_to_onnx_qdq(model, encodings)
    onnx.checker.check_model(qdq_model, full_check=True)
    assert qdq_model.opset_import[0].version >= 19
    # The encodings of x and relu also apply across the Casts, to x_cast and y
    scale_types = {
        init.name.removesuffix("_scale"): init.data_type
        for init in qdq_model.graph.initializer
        if init.name.endswith("_scale")
    }
    assert scale_types == dict.fromkeys(
        ("x", "x_cast", "w", "relu", "y"), onnx.TensorProto.BFLOAT16
    )


def test_encodings_to_onnx_qdq_float16_lossy_scale_warns():
    """
    Given: An int16 encoding on a float16 tensor whose scale is below float16's normal range
    When: Converted to QDQ
    Then: It warns that the scale loses precision, and raises if the scale becomes 0
    """
    model = _float16_model(float16_body=True)
    encodings = {
        "version": "2.0.0",
        "encodings": [
            {
                "name": "relu",
                "output_dtype": "uint16",
                "y_scale": 1e-6,
                "y_zero_point": 0,
            }
        ],
    }
    with patch.object(aimet_onnx.quantsim.logger, "warning") as mock_warning:
        encodings_to_onnx_qdq(model, encodings)
    assert any("lose precision" in call.args[0] for call in mock_warning.call_args_list)

    encodings["encodings"][0]["y_scale"] = 1e-9
    with pytest.raises(RuntimeError, match="become 0 or inf"):
        encodings_to_onnx_qdq(model, encodings)


def test_encodings_to_onnx_qdq_producer_metadata_stays_unique(tmp_dir):
    """
    Given: A model that already carries a "producer" metadata property
    When: Converted to QDQ
    Then: The property is overwritten rather than duplicated, since onnx requires
          metadata_props keys to be unique
    """
    np.random.seed(0)
    torch.manual_seed(0)
    model = single_residual_model(opset_version=21).model
    prop = model.metadata_props.add()
    prop.key = "producer"
    prop.value = "something else"

    sim = QuantizationSimModel(model, config_file="htp_v81")
    sim.compute_encodings([{"input": np.random.randn(1, 3, 32, 32).astype(np.float32)}])
    encodings = _export_encodings(sim, tmp_dir, "1.0.0")

    qdq_model = encodings_to_onnx_qdq(model, encodings)

    producers = [p for p in qdq_model.metadata_props if p.key == "producer"]
    assert len(producers) == 1
    assert producers[0].value.startswith("aimet-onnx")


def test_encodings_to_onnx_qdq_covers_all_encoding_versions():
    """
    Given: The encoding versions AIMET considers valid
    When: Compared against the versions this converter registers a file layout for
    Then: Every valid version is registered, so a version added to AIMET is a deliberate
          decision here rather than being silently read as some other version's layout
    """
    assert set(VALID_ENCODING_VERSIONS) == set(_ENCODING_LOADERS), (
        "AIMET added or removed an encoding version. Register its file layout in "
        "aimet_onnx.quantsim._ENCODING_LOADERS, reusing an existing loader if the layout "
        "is unchanged, and add a test for it."
    )


def test_encodings_to_onnx_qdq_unregistered_version(tmp_dir):
    """
    Given: An encodings file claiming a version with no registered file layout
    When: Converted to QDQ
    Then: It raises ValueError naming the supported versions, rather than guessing at the layout
    """
    np.random.seed(0)
    torch.manual_seed(0)
    model = single_residual_model(opset_version=21)
    sim = QuantizationSimModel(model, config_file="htp_v81")
    sim.compute_encodings([{"input": np.random.randn(1, 3, 32, 32).astype(np.float32)}])
    encodings = _export_encodings(sim, tmp_dir, "1.0.0")
    encodings["version"] = "3.0.0"

    with pytest.raises(ValueError, match="Unsupported encoding version '3.0.0'"):
        encodings_to_onnx_qdq(model, encodings)


def test_encodings_to_onnx_qdq_sections_cover_all_encoding_versions():
    """
    Given: The encoding versions this converter registers a file layout for
    When: Compared against the versions whose required sections are declared
    Then: Every registered layout is validated, so a newly registered version cannot reach a
          loader unchecked
    """
    assert set(_ENCODING_LOADERS) == set(_ENCODING_SECTIONS), (
        "A registered encoding version has no declared sections. Add its required sections to "
        "aimet_onnx.quantsim._ENCODING_SECTIONS so malformed files are reported clearly."
    )


@pytest.mark.parametrize("encoding_version", sorted(_ENCODING_SECTIONS))
def test_encodings_to_onnx_qdq_missing_section(tmp_dir, encoding_version):
    """
    Given: An encodings file with one of its version's required sections removed
    When: Converted to QDQ
    Then: It raises ValueError naming the section, rather than a KeyError from inside a loader
    """
    np.random.seed(0)
    torch.manual_seed(0)
    model = single_residual_model(opset_version=21)
    sim = QuantizationSimModel(model, config_file="htp_v81")
    sim.compute_encodings([{"input": np.random.randn(1, 3, 32, 32).astype(np.float32)}])
    exported = _export_encodings(sim, tmp_dir, encoding_version)

    for section in _ENCODING_SECTIONS[encoding_version]:
        encodings = {k: v for k, v in exported.items() if k != section}

        with pytest.raises(ValueError, match=section):
            encodings_to_onnx_qdq(model, encodings)


@pytest.mark.parametrize("encoding_version", sorted(_ENCODING_SECTIONS))
def test_encodings_to_onnx_qdq_wrong_section_type(tmp_dir, encoding_version):
    """
    Given: An encodings file whose section has the other layout's type, e.g. a 1.0.0 file whose
           param_encodings is a dict as 0.6.1 would store it
    When: Converted to QDQ
    Then: It raises ValueError naming the section, rather than reading zero encodings
    """
    np.random.seed(0)
    torch.manual_seed(0)
    model = single_residual_model(opset_version=21)
    sim = QuantizationSimModel(model, config_file="htp_v81")
    sim.compute_encodings([{"input": np.random.randn(1, 3, 32, 32).astype(np.float32)}])
    exported = _export_encodings(sim, tmp_dir, encoding_version)

    for section, expected_type in _ENCODING_SECTIONS[encoding_version].items():
        # Swap in the type the *other* layout uses for this section.
        wrong_value = [] if expected_type is dict else {}
        encodings = {**exported, section: wrong_value}

        with pytest.raises(ValueError, match=section):
            encodings_to_onnx_qdq(model, encodings)


@pytest.mark.parametrize(
    "param_type, activation_type",
    [("int8", "int8"), ("int4", "int16"), ("float16", "float16")],
)
@pytest.mark.parametrize("encoding_version", ["0.6.1", "1.0.0", "2.0.0", "2.1.0"])
def test_encodings_to_onnx_qdq_validation_accepts_real_exports(
    tmp_dir, encoding_version, param_type, activation_type
):
    """
    Given: A real export, across the quantization schemes whose encodings carry different fields
           -- notably float16, which is a plain cast and so carries no scale at all
    When: Validated
    Then: It is accepted, i.e. no required-field rule is stricter than what AIMET exports
    """
    np.random.seed(0)
    torch.manual_seed(0)
    model = single_residual_model(opset_version=21)
    sim = QuantizationSimModel(
        model,
        config_file="htp_v81",
        param_type=param_type,
        activation_type=activation_type,
    )
    sim.compute_encodings([{"input": np.random.randn(1, 3, 32, 32).astype(np.float32)}])
    encodings = _export_encodings(sim, tmp_dir, encoding_version)

    _validate_encodings(encodings, encoding_version)


@pytest.mark.parametrize("encoding_version", ["1.0.0", "2.0.0", "2.1.0"])
def test_encodings_to_onnx_qdq_validation_accepts_lpbq(tmp_dir, encoding_version):
    """
    Given: An LPBQ export, which carries per_channel_float_scale / per_block_int_scale rather
           than the plain scale fields
    When: Validated
    Then: It is accepted, i.e. the scale check recognizes every spelling of a scale
    """
    np.random.seed(0)
    torch.manual_seed(0)
    model = single_residual_model(opset_version=21)
    sim = QuantizationSimModel(model, config_file="htp_v81")
    set_lpbq_for_params(sim, op_types=["Conv"], bitwidth=4, block_size=4)
    sim.compute_encodings([{"input": np.random.randn(1, 3, 32, 32).astype(np.float32)}])
    encodings = _export_encodings(sim, tmp_dir, encoding_version)

    _validate_encodings(encodings, encoding_version)


def test_encodings_to_onnx_qdq_lpbq_2_1_0(tmp_dir):
    """
    Given: An LPBQ sim exported in 2.1.0, whose LPBQ encodings nest their integer block
           scales in y_scale
    When: Converted to QDQ
    Then: It gives the same Q/DQ grids as the 2.0.0 export
    """
    np.random.seed(0)
    torch.manual_seed(0)
    model = single_residual_model(opset_version=21)
    sim = QuantizationSimModel(model, config_file="htp_v81")
    # QDQ export only supports LPBQ on weights with two non-singleton dimensions
    set_lpbq_for_params(sim, op_types=["Gemm"], bitwidth=4, block_size=4)
    sim.compute_encodings([{"input": np.random.randn(1, 3, 32, 32).astype(np.float32)}])

    encodings_2_1_0 = _export_encodings(sim, tmp_dir, "2.1.0")
    assert any(isinstance(e["y_scale"], dict) for e in encodings_2_1_0["encodings"])
    assert not any("per_block_int_scale" in e for e in encodings_2_1_0["encodings"])
    encodings_2_0_0 = _export_encodings(sim, tmp_dir, "2.0.0")

    assert _qdq_signature(encodings_to_onnx_qdq(model, encodings_2_1_0)) == (
        _qdq_signature(encodings_to_onnx_qdq(model, encodings_2_0_0))
    )


@pytest.mark.parametrize(
    "field, bad_value",
    [("x_scale", 0.0), ("x_scale", -1.0), ("x_scale", float("nan")), ("x", "a")],
)
def test_encodings_to_onnx_qdq_lpbq_2_1_0_invalid_nested_scale(
    tmp_dir, field, bad_value
):
    """
    Given: A 2.1.0 LPBQ export whose nested y_scale holds a non-positive or non-finite float
           scale (x_scale) or a non-numeric quantized scale (x)
    When: Converted to QDQ
    Then: It raises, naming the nested field
    """
    np.random.seed(0)
    torch.manual_seed(0)
    model = single_residual_model(opset_version=21)
    sim = QuantizationSimModel(model, config_file="htp_v81")
    set_lpbq_for_params(sim, op_types=["Gemm"], bitwidth=4, block_size=4)
    sim.compute_encodings([{"input": np.random.randn(1, 3, 32, 32).astype(np.float32)}])
    encodings = _export_encodings(sim, tmp_dir, "2.1.0")

    entry = next(e for e in encodings["encodings"] if isinstance(e["y_scale"], dict))
    values = np.array(entry["y_scale"][field], dtype=object)
    values.flat[0] = bad_value
    entry["y_scale"][field] = values.tolist()

    with pytest.raises(ValueError, match=f"y_scale.{field}"):
        encodings_to_onnx_qdq(model, encodings)


def test_encodings_to_onnx_qdq_mixed_version_entry(tmp_dir):
    """
    Given: A 2.0.0 file with an entry carrying 'bw', the marker of a 1.0.0 encoding
    When: Converted to QDQ
    Then: It raises, rather than parsing that entry as 1.0.0. EncodingBase re-derives each
          entry's version from its own fields and ignores the version the file declares
    """
    np.random.seed(0)
    torch.manual_seed(0)
    model = single_residual_model(opset_version=21)
    sim = QuantizationSimModel(model, config_file="htp_v81")
    sim.compute_encodings([{"input": np.random.randn(1, 3, 32, 32).astype(np.float32)}])
    encodings = _export_encodings(sim, tmp_dir, "2.0.0")
    encodings["encodings"][0]["bw"] = 8

    with pytest.raises(ValueError, match="older encoding version"):
        encodings_to_onnx_qdq(model, encodings)


@pytest.mark.parametrize(
    "bad_scale", [0.0, -0.125, float("nan"), float("inf"), "0.125"]
)
def test_encodings_to_onnx_qdq_degenerate_scale(tmp_dir, bad_scale):
    """
    Given: An encoding whose scale is non-positive, non-finite, or not a number
    When: Converted to QDQ
    Then: It raises, rather than emitting a graph ONNX runs while producing zeros or NaNs
    """
    np.random.seed(0)
    torch.manual_seed(0)
    model = single_residual_model(opset_version=21)
    sim = QuantizationSimModel(model, config_file="htp_v81")
    sim.compute_encodings([{"input": np.random.randn(1, 3, 32, 32).astype(np.float32)}])
    encodings = _export_encodings(sim, tmp_dir, "2.0.0")
    for entry in encodings["encodings"]:
        if isinstance(entry.get("y_scale"), float):
            entry["y_scale"] = bad_scale
            break

    with pytest.raises(ValueError, match="y_scale"):
        encodings_to_onnx_qdq(model, encodings)


def test_encodings_to_onnx_qdq_zero_point_out_of_dtype_range(tmp_dir):
    """
    Given: A uint8 encoding whose zero point does not fit in a uint8
    When: Converted to QDQ
    Then: It raises, rather than wrapping the value on write and shifting the whole grid
    """
    np.random.seed(0)
    torch.manual_seed(0)
    model = single_residual_model(opset_version=21)
    sim = QuantizationSimModel(model, config_file="htp_v81")
    sim.compute_encodings([{"input": np.random.randn(1, 3, 32, 32).astype(np.float32)}])
    encodings = _export_encodings(sim, tmp_dir, "2.0.0")
    patched = False
    for entry in encodings["encodings"]:
        if entry.get("output_dtype") == "uint8" and "y_zero_point" in entry:
            entry["y_zero_point"] = 99999
            patched = True
            break
    assert patched, "fixture carried no uint8 activation encoding to corrupt"

    with pytest.raises(ValueError, match="y_zero_point"):
        encodings_to_onnx_qdq(model, encodings)


def test_encodings_to_onnx_qdq_duplicate_encoding(tmp_dir):
    """
    Given: Two encodings naming the same tensor
    When: Converted to QDQ
    Then: It raises. The loaders key by name, so one would be applied and the other dropped
    """
    np.random.seed(0)
    torch.manual_seed(0)
    model = single_residual_model(opset_version=21)
    sim = QuantizationSimModel(model, config_file="htp_v81")
    sim.compute_encodings([{"input": np.random.randn(1, 3, 32, 32).astype(np.float32)}])
    encodings = _export_encodings(sim, tmp_dir, "2.0.0")
    encodings["encodings"].append(dict(encodings["encodings"][0]))

    with pytest.raises(ValueError, match="more than one encoding"):
        encodings_to_onnx_qdq(model, encodings)


@pytest.mark.parametrize("encoding_version", ["0.6.1", "1.0.0"])
def test_encodings_to_onnx_qdq_tensor_in_both_legacy_sections(
    tmp_dir, encoding_version
):
    """
    Given: A legacy file naming one tensor in both activation_encodings and param_encodings
    When: Converted to QDQ
    Then: It raises. The loaders merge with `param | activation`, so one encoding is dropped
    """
    np.random.seed(0)
    torch.manual_seed(0)
    model = single_residual_model(opset_version=21)
    sim = QuantizationSimModel(model, config_file="htp_v81")
    sim.compute_encodings([{"input": np.random.randn(1, 3, 32, 32).astype(np.float32)}])
    encodings = _export_encodings(sim, tmp_dir, encoding_version)

    if encoding_version == "0.6.1":
        name, entry = next(iter(encodings["param_encodings"].items()))
        encodings["activation_encodings"][name] = entry
    else:
        entry = encodings["param_encodings"][0]
        encodings["activation_encodings"].append(dict(entry))

    with pytest.raises(ValueError, match="both"):
        encodings_to_onnx_qdq(model, encodings)


@pytest.mark.parametrize("encoding_version", ["0.6.1", "1.0.0"])
def test_encodings_to_onnx_qdq_legacy_affine_missing_offset(tmp_dir, encoding_version):
    """
    Given: A legacy integer encoding with no offset, which the affine parser reads unconditionally
    When: Converted to QDQ
    Then: It raises ValueError naming the field, rather than a KeyError from inside the parser
    """
    np.random.seed(0)
    torch.manual_seed(0)
    model = single_residual_model(opset_version=21)
    sim = QuantizationSimModel(model, config_file="htp_v81")
    sim.compute_encodings([{"input": np.random.randn(1, 3, 32, 32).astype(np.float32)}])
    encodings = _export_encodings(sim, tmp_dir, encoding_version)

    if encoding_version == "0.6.1":
        for entry in encodings["param_encodings"].values():
            for element in entry:
                element.pop("offset", None)
    else:
        for entry in encodings["param_encodings"]:
            entry.pop("offset", None)

    with pytest.raises(ValueError, match="offset"):
        encodings_to_onnx_qdq(model, encodings)


def test_encodings_to_onnx_qdq_unknown_enc_type(tmp_dir):
    """
    Given: A 1.0.0 encoding with an enc_type the parser does not implement
    When: Converted to QDQ
    Then: It raises ValueError listing the supported values, rather than failing later
    """
    np.random.seed(0)
    torch.manual_seed(0)
    model = single_residual_model(opset_version=21)
    sim = QuantizationSimModel(model, config_file="htp_v81")
    sim.compute_encodings([{"input": np.random.randn(1, 3, 32, 32).astype(np.float32)}])
    encodings = _export_encodings(sim, tmp_dir, "1.0.0")
    encodings["param_encodings"][0]["enc_type"] = "NOT_A_TYPE"

    with pytest.raises(ValueError, match="enc_type"):
        encodings_to_onnx_qdq(model, encodings)


def test_encodings_to_onnx_qdq_blockwise_without_block_size(tmp_dir):
    """
    Given: A 1.0.0 encoding declaring a blockwise enc_type but carrying no block_size
    When: Converted to QDQ
    Then: It raises ValueError, rather than a KeyError from the blockwise branch
    """
    np.random.seed(0)
    torch.manual_seed(0)
    model = single_residual_model(opset_version=21)
    sim = QuantizationSimModel(model, config_file="htp_v81")
    sim.compute_encodings([{"input": np.random.randn(1, 3, 32, 32).astype(np.float32)}])
    encodings = _export_encodings(sim, tmp_dir, "1.0.0")
    encodings["param_encodings"][0]["enc_type"] = "PER_BLOCK"
    encodings["param_encodings"][0].pop("block_size", None)

    with pytest.raises(ValueError, match="block_size"):
        encodings_to_onnx_qdq(model, encodings)


def test_encodings_to_onnx_qdq_non_dict_encodings(tmp_dir):
    """
    Given: Encodings that are neither a dict nor a path to an encodings file
    When: Converted to QDQ
    Then: It raises ValueError, rather than AttributeError from .get on the wrong type
    """
    model = single_residual_model(opset_version=21)

    with pytest.raises(ValueError, match="dict or a path"):
        encodings_to_onnx_qdq(model, [{"name": "input"}])


def test_encodings_to_onnx_qdq_non_dict_encodings_file(tmp_dir):
    """
    Given: An encodings file that is valid JSON but whose top level is a list
    When: Converted to QDQ
    Then: It raises ValueError, since the encodings format requires a top-level dict
    """
    model = single_residual_model(opset_version=21)
    path = os.path.join(tmp_dir, "list.encodings")
    with open(path, "w") as f:
        json.dump([{"name": "input"}], f)

    with pytest.raises(ValueError, match="dict at the top level"):
        encodings_to_onnx_qdq(model, path)


def test_encodings_to_onnx_qdq_2_1_0_shares_2_x_layout(tmp_dir):
    """
    Given: A 2.0.0 encodings file relabelled as 2.1.0, which shares the flat "encodings"
           list layout. aimet-onnx cannot export 2.1.0 directly -- only aimet-torch writes
           it -- so relabelling is how the shared layout is exercised here.
    When: Both are converted to QDQ
    Then: The results are identical, i.e. 2.1.0 routes to the 2.x loader rather than being
          rejected or read as a different layout
    """
    np.random.seed(0)
    torch.manual_seed(0)
    model = single_residual_model(opset_version=21)
    sim = QuantizationSimModel(model, config_file="htp_v81")
    sim.compute_encodings([{"input": np.random.randn(1, 3, 32, 32).astype(np.float32)}])

    encodings = _export_encodings(sim, tmp_dir, "2.0.0")
    assert encodings["version"] == "2.0.0"
    from_2_0_0 = encodings_to_onnx_qdq(model, encodings)

    from_2_1_0 = encodings_to_onnx_qdq(model, dict(encodings, version="2.1.0"))

    assert from_2_1_0 == from_2_0_0


def test_encodings_to_onnx_qdq_unmatched_encoding(tmp_dir):
    """
    Given: An encoding naming a tensor that is not in the model, i.e. the model and the
           encodings came from different exports of the graph
    When: Converted to QDQ
    Then: It raises, since there is nothing to attach the encoding to
    When: Converted to QDQ with strict=False
    Then: The unmatched encoding is skipped with a warning, and the rest convert exactly as
          they would without it
    """
    np.random.seed(0)
    torch.manual_seed(0)
    model = single_residual_model(opset_version=21)
    sim = QuantizationSimModel(model, config_file="htp_v81")
    sim.compute_encodings([{"input": np.random.randn(1, 3, 32, 32).astype(np.float32)}])
    encodings = _export_encodings(sim, tmp_dir, "1.0.0")
    expected = encodings_to_onnx_qdq(model, copy.deepcopy(encodings))
    encodings["param_encodings"].append(
        dict(encodings["param_encodings"][0], name="onnx::MatMul_does_not_exist")
    )

    with pytest.raises(RuntimeError, match="not found in the model"):
        encodings_to_onnx_qdq(model, encodings)

    with patch.object(aimet_onnx.quantsim.logger, "warning") as mock_warning:
        qdq_model = encodings_to_onnx_qdq(model, encodings, strict=False)

    qdq_model = encodings_to_onnx_qdq(model, encodings, strict=False)

    assert qdq_model == expected
    assert "onnx::MatMul_does_not_exist" in str(mock_warning.call_args)


def test_encodings_to_onnx_qdq_preserves_output_names(tmp_dir):
    """
    Given: A model whose output is quantized
    When: Converted to QDQ
    Then: The output keeps its name AND carries the quantized value, rather than the
          dangling QDQ chain being left unused
    """
    np.random.seed(0)
    torch.manual_seed(0)
    model = single_residual_model(opset_version=21).model
    sim = QuantizationSimModel(model, config_file="htp_v81")
    sim.compute_encodings([{"input": np.random.randn(1, 3, 32, 32).astype(np.float32)}])
    encodings = _export_encodings(sim, tmp_dir, "1.0.0")

    original_outputs = [out.name for out in model.graph.output]
    qdq_model = encodings_to_onnx_qdq(model, encodings)

    assert [out.name for out in qdq_model.graph.output] == original_outputs

    producers = {out: node for node in qdq_model.graph.node for out in node.output}
    for name in original_outputs:
        assert producers[name].op_type == "DequantizeLinear"


def test_encodings_to_onnx_qdq_accepts_paths(tmp_dir):
    """
    Given: A model and encodings saved to disk
    When: Converted to QDQ by path
    Then: The result matches passing the in-memory objects
    """
    np.random.seed(0)
    torch.manual_seed(0)
    model = single_residual_model(opset_version=21).model
    sim = QuantizationSimModel(model, config_file="htp_v81")
    sim.compute_encodings([{"input": np.random.randn(1, 3, 32, 32).astype(np.float32)}])
    sim.export(tmp_dir, "model", encoding_version="1.0.0")

    model_path = os.path.join(tmp_dir, "model.onnx")
    onnx.save_model(model, model_path)
    encodings_path = os.path.join(tmp_dir, "model.encodings")

    from_paths = encodings_to_onnx_qdq(model_path, encodings_path)
    with open(encodings_path) as f:
        from_objects = encodings_to_onnx_qdq(model, json.load(f))

    assert from_paths == from_objects


@pytest.mark.parallel
@pytest.mark.skipif(
    "CUDAExecutionProvider" not in ort.get_available_providers(),
    reason="Not stable with CPUExecutionProvider",
)
@pytest.mark.cuda()
@pytest.mark.parametrize("prequantize_constants", [False, True])
@pytest.mark.parametrize("export_int32_bias_encodings", [False, True])
@pytest.mark.parametrize(
    "param_dtype, activation_dtype",
    [
        ("int4", "int16"),
        ("int4", "float16"),
        ("int8", "int8"),
        ("int8", "int16"),
        ("float16", "float16"),
        ("int4", "int8"),
    ],
)
@pytest.mark.parametrize(
    "model_factory, tolerance, output_name",
    [  # Note: use larger tolerance to account for fp16 scales in QDQ model
        (
            partial(single_residual_model, opset_version=21, dtype=torch.float16),
            2,
            "output",
        ),
        (
            partial(
                models_for_tests.model_with_constant,
                tensor_type=onnx.TensorProto.FLOAT16,
            ),
            2,
            "output",
        ),
        (
            partial(
                models_for_tests.model_with_cast, tensor_type=onnx.TensorProto.FLOAT16
            ),
            2,
            "relu_output",
        ),
    ],
)
def test_fp16_qdq_export(
    model_factory,
    tolerance: int,
    output_name: str,
    param_dtype: str,
    activation_dtype: str,
    export_int32_bias_encodings: bool,
    prequantize_constants: bool,
):
    # TODO: Enable these tests once fp32 internal precision is supported for fp16 quantizers
    if "int16" in (param_dtype, activation_dtype):
        pytest.skip("int16 QDQ is not stable with fp16 models")

    ort.set_seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

    model = model_factory()
    if isinstance(model, ort.quantization.onnx_model.ONNXModel):
        model = model.model

    init_dtypes = _get_tensor_dtypes(model)

    sim = QuantizationSimModel(
        model,
        param_type=param_dtype,
        activation_type=activation_dtype,
        config_file="htp_v81",
        providers=providers,
    )

    """
    When: Export fp16 onnx QDQ model with sim.to_onnx_qdq()
    """
    input = make_dummy_input(sim.model.model)
    sim.compute_encodings([input])

    if export_int32_bias_encodings:
        # FIXME: Need extra tolerance due to numerical instability of AIMET int32 bias qdq.
        tolerance += 1

    (out_sim,) = sim.session.run(None, input)

    onnx_qdq_model = sim.to_onnx_qdq(
        export_int32_bias=export_int32_bias_encodings,
        prequantize_constants=prequantize_constants,
    )

    # NOTE: Should disable all ORT graph optimization to circumvent known bugs
    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL

    """
    Then: Output of the onnx QDQ model should be equal to that of sim.session
    """
    if "int" in activation_dtype:
        # Allow off-by-N error
        atol = (
            tolerance * sim._get_enabled_quantizer(output_name).get_encodings()[0].delta
        )
    else:
        # Allow off-by-3 error, using float16.eps as a pseudo-scale
        atol = 3 * np.finfo(np.float16).eps

    rtol = 1e-3 * tolerance
    sess = ort.InferenceSession(
        onnx_qdq_model.SerializeToString(),
        sess_options=sess_options,
        providers=providers,
    )
    (out_onnx_qdq,) = sess.run(None, input)
    assert np.allclose(out_sim, out_onnx_qdq, atol=atol, rtol=rtol)

    dq_tensor_map = {
        node.name: (node.input[1], node.output[0])
        for node in onnx_qdq_model.graph.node
        if node.op_type == "DequantizeLinear"
    }
    qdq_dtypes = _get_tensor_dtypes(onnx_qdq_model)

    # Tensors present in the original graph should be unchanged (does not include pre-quantized constants)
    for name, dtype in init_dtypes.items():
        if name in qdq_dtypes:
            assert dtype == qdq_dtypes[name]

    # Dequantized tensor values should match the unquantized values from the original graph
    for name, (scale, output) in dq_tensor_map.items():
        assert qdq_dtypes[scale] == qdq_dtypes[output]
        assert (
            qdq_dtypes[output]
            == init_dtypes[output.removesuffix("_updated").removesuffix("_qdq")]
        )


@pytest.mark.parallel
@pytest.mark.parametrize("prequantize_constants", [False, True])
@pytest.mark.parametrize("input_model_opset", range(9, 22))
@pytest.mark.parametrize(
    "param_bw, act_bw, per_channel, minimum_required_opset",
    [
        (4, 8, False, 21),
        (4, 16, False, 21),
        (8, 8, False, 10),
        (8, 16, False, 21),
        (16, 16, False, 21),
        (4, 16, True, 21),
        (8, 8, True, 13),
        (8, 16, True, 21),
        (16, 16, True, 21),
        (8, 12, True, -1),
    ],
)
def test_onnx_qdq_opset_compatibility(
    input_model_opset: int,
    param_bw: int,
    act_bw: int,
    per_channel: bool,
    minimum_required_opset: int,
    prequantize_constants: bool,
):
    ort.set_seed(1)
    np.random.seed(1)
    torch.random.manual_seed(1)

    input_shape = (1, 3, 32, 32)
    model = single_residual_model(opset_version=input_model_opset)
    input_names = [inp.name for inp in model.graph().input]
    output_names = [out.name for out in model.graph().output]

    config_file = "htp_v81" if per_channel else get_path_for_per_tensor_config()
    sim = QuantizationSimModel(
        model,
        param_type=qtype.int(param_bw),
        activation_type=qtype.int(act_bw),
        config_file=config_file,
    )
    input = np.random.randn(*input_shape).astype(np.float32)
    sim.compute_encodings([{"input": input}])

    if minimum_required_opset < 0:
        with pytest.raises(RuntimeError):
            onnx_qdq_model = sim.to_onnx_qdq(
                prequantize_constants=prequantize_constants
            )
        return

    (out_sim,) = sim.session.run(None, {"input": input})

    """
    When: Create a pure onnx model with sim.to_onnx_qdq()
    Then:
      1. Onnx opset should be upgraded to minimum required opset if needed
      2. Should pass onnx checker
    """
    onnx_qdq_model = sim.to_onnx_qdq(prequantize_constants=prequantize_constants)
    output_model_opset = onnx_qdq_model.opset_import[0].version
    assert output_model_opset == max(input_model_opset, minimum_required_opset)
    onnx.checker.check_model(onnx_qdq_model)

    op_map = {node.name: node for node in onnx_qdq_model.graph.node}
    output_to_op_map = dict()
    for node in op_map.values():
        tensor_name = node.output[0]
        output_to_op_map[tensor_name] = node

    param_names = set(
        param.name
        for op in sim.connected_graph.get_all_ops().values()
        for param, _ in op.parameters.values()
    )
    q_nodes = [
        node for node in onnx_qdq_model.graph.node if node.op_type == "QuantizeLinear"
    ]
    expected_output_dtypes = {
        q.output[0]: getattr(onnx.TensorProto, f"INT{param_bw}")
        if q.input[0] in param_names
        else getattr(onnx.TensorProto, f"UINT{act_bw}")
        for q in q_nodes
    }

    """
    Then: Exported model should preserve the original I/O names
    """
    assert input_names == [inp.name for inp in onnx_qdq_model.graph.input]
    assert output_names == [out.name for out in onnx_qdq_model.graph.output]

    """
    Then: Model input/outputs should be associated with QDQ
    """
    input_names = set(inp.name for inp in onnx_qdq_model.graph.input)
    output_names = set(out.name for out in onnx_qdq_model.graph.output)

    for node in onnx_qdq_model.graph.node:
        if node.input and node.input[0] in input_names:
            assert node.op_type == "QuantizeLinear"
            input_names.remove(node.input[0])
        if node.output and node.output[0] in output_names:
            assert node.op_type == "DequantizeLinear"
            output_names.remove(node.output[0])

    assert not input_names
    assert not output_names

    """
    When: Infer output dtype of QuantizeLinear
    Then: Output dtype should match expected param/activatoin dtype
    """
    onnx_qdq_model = onnx.shape_inference.infer_shapes(onnx_qdq_model)

    for val in onnx_qdq_model.graph.value_info:
        if val.name in expected_output_dtypes:
            expected_dtype = expected_output_dtypes[val.name]
            assert val.type.tensor_type.elem_type == expected_dtype

    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL

    """
    Then: Output of the pure onnx model should be equal to that of sim.session
    """
    # Allow off-by-1 error
    atol = sim.qc_quantize_op_dict["output"].get_encodings()[0].delta
    if sys.platform != "linux":
        atol *= 2  # Windows tends to have larger numerical differences
    rtol = 1e-3
    sess = ort.InferenceSession(
        onnx_qdq_model.SerializeToString(), sess_options=sess_options
    )
    (out_onnx_qdq,) = sess.run(None, {"input": input})
    assert np.allclose(out_sim, out_onnx_qdq, atol=atol, rtol=rtol)


def test_nan_handling_alignment_with_onnxruntime():
    """
    When: Quantizer gets NaN input tensor
    Then: Output should match that of equivalent onnx QDQ graph
    """
    model = onnx.helper.make_model(
        onnx.helper.make_graph(
            name="nan_model",
            inputs=[
                onnx.helper.make_tensor_value_info("input", onnx.TensorProto.FLOAT, [2])
            ],
            outputs=[
                onnx.helper.make_tensor_value_info(
                    "output", onnx.TensorProto.FLOAT, [2]
                )
            ],
            initializer=[
                onnx.helper.make_tensor(
                    name="scale",
                    data_type=onnx.TensorProto.FLOAT,
                    dims=[1],
                    vals=np.array([0.1], dtype=np.float32),
                ),
                onnx.helper.make_tensor(
                    name="zero_point",
                    data_type=onnx.TensorProto.INT8,
                    dims=[1],
                    vals=np.array([-10], dtype=np.int8),
                ),
            ],
            nodes=[
                onnx.helper.make_node(
                    "Identity",
                    inputs=["input"],
                    outputs=["output_updated"],
                    name="placeholder",
                ),
                onnx.helper.make_node(
                    "QuantizeLinear",
                    inputs=["output_updated", "scale", "zero_point"],
                    outputs=["quantized"],
                    name="quantize",
                ),
                onnx.helper.make_node(
                    "DequantizeLinear",
                    inputs=["quantized", "scale", "zero_point"],
                    outputs=["output"],
                    name="dequantize",
                ),
            ],
        ),
        opset_imports=[onnx.helper.make_opsetid("", 18)],
        ir_version=11,
    )
    onnx.checker.check_model(model)
    providers = (
        ["CUDAExecutionProvider"]
        if "CUDAExecutionProvider" in ort.get_available_providers()
        else ["CPUExecutionProvider"]
    )
    sim = QuantizationSimModel.from_onnx_qdq(
        copy.deepcopy(model), providers=providers, strict=True
    )

    nan_tensor = np.array([-np.nan, np.nan], dtype=np.float32)
    sim_out = sim.session.run(None, {"input": nan_tensor})[0]
    ort_sess = ort.InferenceSession(model.SerializeToString())
    ort_out = ort_sess.run(None, {"input": nan_tensor})[0]

    assert np.all(sim_out == ort_out)


@pytest.mark.parametrize(
    "model_factory",
    [
        model_with_split_matmul,
        conv_relu,
    ],
)
def test_insert_data_movement_op_quantizers(model_factory):
    if model_factory == conv_relu:
        pytest.skip(reason="Need another PR to pass this case")

    model = model_factory()
    sim = QuantizationSimModel(model)
    input_name = sim.model.model.graph.input[0].name
    input_shape = tuple(
        dim.dim_value
        for dim in sim.model.model.graph.input[0].type.tensor_type.shape.dim
    )
    inputs = {input_name: np.random.randn(*input_shape).astype(np.float32)}
    sim.compute_encodings(lambda session: session.run(None, inputs))

    onnx_qdq_before = sim.to_onnx_qdq(prequantize_constants=False)

    """
    When: Call to_onnx_qdq()
    Then:
      1. All node outputs should fed into QuantizeLinear
      2. All node inputs should be an output of DequantizeLinear
      3. Model output should be EQUAL with/without data movement op output QDQ
    """
    onnx_qdq_after = sim.to_onnx_qdq(prequantize_constants=False)

    q_nodes = [
        node for node in onnx_qdq_after.graph.node if node.op_type == "QuantizeLinear"
    ]
    all_outputs = itertools.chain(
        *(
            node.output
            for node in onnx_qdq_after.graph.node
            if node.op_type not in ("QuantizeLinear", "DequantizeLinear")
        )
    )
    for output in all_outputs:
        assert any(output == q.input[0] for q in q_nodes)

    dq_nodes = [
        node for node in onnx_qdq_after.graph.node if node.op_type == "DequantizeLinear"
    ]
    all_inputs = itertools.chain(
        node.input[0]
        for node in onnx_qdq_after.graph.node
        if node.op_type not in ("QuantizeLinear", "DequantizeLinear")
    )
    for input in all_inputs:
        assert any(input == dq.output[0] for dq in dq_nodes)

    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess_before = ort.InferenceSession(
        onnx_qdq_before.SerializeToString(), sess_options=sess_options
    )
    sess_after = ort.InferenceSession(
        onnx_qdq_after.SerializeToString(), sess_options=sess_options
    )
    for _ in range(10):
        inputs = {input_name: np.random.randn(*input_shape).astype(np.float32)}
        outputs_before = sess_before.run(None, inputs)
        outputs_after = sess_after.run(None, inputs)
        for out_before, out_after in zip(outputs_before, outputs_after):
            assert np.all(out_before == out_after)


@pytest.mark.parametrize("internal_dtype", [torch.float32, torch.float16])
def test_insert_data_movement_op_quantizers_through_noop_cast(internal_dtype):
    """
    Given: input -> Cast -> Mul -> [Cast] -> Slice -> Transpose -> Reshape -> Unsqueeze
           -> Transpose -> Cast -> output, with and without the no-op Cast to Mul's dtype
    When: Call to_onnx_qdq()
    Then: The model with the no-op Cast should get the same QDQ as the model without it,
          plus a QDQ on the Cast output with the same encoding as Mul's output
    """

    def get_qdq_encodings(with_cast):
        model = models_for_tests.cast_chain_data_movement_model(
            with_cast, internal_dtype
        )
        sim = QuantizationSimModel(model)
        inputs = {"input": np.random.randn(8, 16).astype(np.float32)}
        sim.compute_encodings(lambda session: session.run(None, inputs))
        onnx_qdq = sim.to_onnx_qdq(prequantize_constants=False)
        initializers = {
            init.name: onnx.numpy_helper.to_array(init)
            for init in onnx_qdq.graph.initializer
        }
        return {
            node.input[0]: (
                initializers[node.input[1]].tolist(),
                initializers[node.input[2]].tolist(),
            )
            for node in onnx_qdq.graph.node
            if node.op_type == "QuantizeLinear"
        }

    np.random.seed(0)
    without_cast = get_qdq_encodings(with_cast=False)
    np.random.seed(0)
    with_cast = get_qdq_encodings(with_cast=True)

    assert with_cast == {
        **without_cast,
        "/Cast_1_output_0": without_cast["/Mul_output_0"],
    }


def _cast_model(input_dtype, cast_to):
    """input -> Cast(to=cast_to) -> output"""
    return onnx.helper.make_model(
        onnx.helper.make_graph(
            name="cast",
            inputs=[onnx.helper.make_tensor_value_info("input", input_dtype, [4])],
            outputs=[onnx.helper.make_tensor_value_info("output", cast_to, [4])],
            nodes=[onnx.helper.make_node("Cast", ["input"], ["output"], to=cast_to)],
        ),
        opset_imports=[onnx.helper.make_opsetid("", 17)],
    )


@pytest.mark.parametrize(
    "cast_to, expect_propagation",
    [
        (onnx.TensorProto.FLOAT, True),
        (onnx.TensorProto.FLOAT16, True),
        (onnx.TensorProto.BFLOAT16, True),
        (onnx.TensorProto.INT32, False),
    ],
)
def test_derive_data_movement_op_encodings_through_cast(cast_to, expect_propagation):
    """
    Given: input -> Cast(to=cast_to) -> output
    When: Call _derive_data_movement_op_encodings with an encoding on input
    Then: The encoding should pass through the Cast only if cast_to is a float dtype,
          since QDQ(Cast(QDQ(x))) == Cast(QDQ(x)) for any float target dtype
    """
    model = _cast_model(onnx.TensorProto.FLOAT, cast_to)
    encoding = {"output_dtype": "uint8", "y_scale": 0.1, "y_zero_point": 0}

    derived = _derive_data_movement_op_encodings(model, {"input": encoding})
    assert derived.keys() == ({"output"} if expect_propagation else set())


@pytest.mark.parametrize("config_file", [None, "htp_v81"])
@pytest.mark.parametrize(
    "src_dtype, np_dtype, expect_quantized",
    [
        (onnx.TensorProto.BOOL, np.bool_, True),
        (onnx.TensorProto.INT32, np.int32, True),
        (onnx.TensorProto.UINT32, np.uint32, True),
        (onnx.TensorProto.INT64, np.int64, True),
        (onnx.TensorProto.UINT64, np.uint64, True),
        (onnx.TensorProto.FLOAT, np.float32, False),
    ],
)
def test_non_float_to_float_cast_output_quantized(
    tmp_dir, config_file, src_dtype, np_dtype, expect_quantized
):
    """
    Given: mask_input -> Cast(to=FLOAT) -> mask -> Mul(input, mask) -> output
    When: Create QuantizationSimModel, compute_encodings() and export()
    Then: The Cast output quantizer should be enabled, and its encoding exported, if
          mask_input is a bool or integer, even though the config disables Cast outputs.
          A float-to-float Cast output should stay unquantized, as the config says
    """
    model = make_model(
        onnx.helper.make_graph(
            name="cast_to_float",
            inputs=[
                onnx.helper.make_tensor_value_info(
                    "input", onnx.TensorProto.FLOAT, [4]
                ),
                onnx.helper.make_tensor_value_info("mask_input", src_dtype, [4]),
            ],
            outputs=[
                onnx.helper.make_tensor_value_info(
                    "output", onnx.TensorProto.FLOAT, [4]
                )
            ],
            nodes=[
                onnx.helper.make_node(
                    "Cast", ["mask_input"], ["mask"], to=onnx.TensorProto.FLOAT
                ),
                onnx.helper.make_node("Mul", ["input", "mask"], ["output"]),
            ],
        ),
        opset_imports=[onnx.helper.make_opsetid("", 17)],
    )
    kwargs = {"config_file": config_file} if config_file else {}
    sim = QuantizationSimModel(model, **kwargs)
    assert sim.qc_quantize_op_dict["mask"].enabled == expect_quantized

    sim.compute_encodings(
        [
            {
                "input": np.array([-1.0, -0.5, 0.5, 1.0], dtype=np.float32),
                "mask_input": np.array([0, 1, 1, 0]).astype(np_dtype),
            }
        ]
    )
    if not expect_quantized:
        return

    encodings = _export_encodings(sim, tmp_dir, "1.0.0")
    activation_encodings = {e["name"] for e in encodings["activation_encodings"]}
    assert "mask" in activation_encodings


def test_derive_data_movement_op_encodings_not_backward_through_cast():
    """
    Given: input (int64) -> Cast(to=FLOAT) -> output
    When: Call _derive_data_movement_op_encodings with an encoding on output
    Then: The encoding should not pass back to input, which isn't a float tensor
    """
    model = _cast_model(onnx.TensorProto.INT64, onnx.TensorProto.FLOAT)
    encoding = {"output_dtype": "uint8", "y_scale": 0.1, "y_zero_point": 0}

    derived = _derive_data_movement_op_encodings(model, {"output": encoding})
    assert not derived


def test_encodings_to_onnx_qdq_through_float_cast(tmp_dir):
    """
    Given: input -> Cast -> Mul -> Cast -> Slice -> Transpose -> Reshape -> Unsqueeze
           -> Transpose -> Cast -> output, and its exported encodings
    When: Call encodings_to_onnx_qdq()
    Then: Every Cast and data movement op output should have a QDQ
    """
    np.random.seed(0)
    model = models_for_tests.cast_chain_data_movement_model(with_cast=True)
    sim = QuantizationSimModel(model)
    sim.compute_encodings([{"input": np.random.randn(8, 16).astype(np.float32)}])
    encodings = _export_encodings(sim, tmp_dir, "2.0.0")

    qdq_model = encodings_to_onnx_qdq(model, encodings)
    quantized = {
        node.input[0]
        for node in qdq_model.graph.node
        if node.op_type == "QuantizeLinear"
    }
    data_movement_ops = ("Cast", "Slice", "Transpose", "Reshape", "Unsqueeze")
    # Checked on qdq_model, which renames the graph output's producer to keep its name
    nodes = [node for node in qdq_model.graph.node if node.op_type in data_movement_ops]
    assert len(nodes) == 8
    assert [node.name for node in nodes if node.output[0] not in quantized] == []


@pytest.mark.parametrize("fuse_supergroups", [False, True])
@pytest.mark.parametrize(
    "model_factory", [model_with_split_matmul, reshape_with_multiple_consumers]
)
def test_insert_data_movement_op_edge_case(model_factory, fuse_supergroups):
    """
    Given: Model with edge case scenarios

      model_with_split_matmul:

                         +--> Quantize
          input -> Split +--> ...
                         +--> ...

      reshape_with_multiple_consumers:

                           +--> Quantize
          input -> Reshape +
                           +--> ...
    """
    model = model_factory()
    if fuse_supergroups:
        model = _fuse_all_supergroups(model)

    with patch("aimet_onnx.quantsim.op_outputs_to_ignore", []):
        sim = QuantizationSimModel(model)

    # Disable all quantizers...
    for qtzr in sim.qc_quantize_op_dict.values():
        qtzr.enabled = False

    # Except output of Reshape and Split
    for node in sim.model.model.graph.node:
        if node.op_type in ("Reshape", "Split"):
            for output in node.output:
                sim.qc_quantize_op_dict[output].enabled = True

    input_name = sim.model.model.graph.input[0].name
    input_shape = tuple(
        dim.dim_value
        for dim in sim.model.model.graph.input[0].type.tensor_type.shape.dim
    )
    inputs = {input_name: np.random.randn(*input_shape).astype(np.float32)}
    sim.compute_encodings(lambda session: session.run(None, inputs))
    onnx_qdq_before = sim.to_onnx_qdq(prequantize_constants=False)

    """
    When: Call to_onnx_qdq()
    Then: Output encoding should NOT be reused for input quantization
    """
    onnx_qdq_after = sim.to_onnx_qdq(prequantize_constants=False)
    assert onnx_qdq_before == onnx_qdq_after


@pytest.mark.parallel
@pytest.mark.parametrize("prequantize_constants", [False, True])
@pytest.mark.parametrize("seed", range(10))
def test_to_onnx_qdq_lpbq(seed: int, prequantize_constants: bool):
    ort.set_seed(seed)
    np.random.seed(seed)

    model = standalone_gemm(in_channels=16, out_channels=16)
    sim = QuantizationSimModel(
        model,
        param_type="int4",
        activation_type="int16",
        config_file="htp_v81",
    )

    set_grouped_blockwise_quantization_for_weights(
        sim,
        op_types=("MatMul", "Conv", "Gemm"),
        bitwidth=4,
        decompressed_bw=8,
        block_size=4,
        strict=False,
    )

    input_shape = tuple(
        dim.dim_value
        for dim in sim.model.model.graph.input[0].type.tensor_type.shape.dim
    )
    input = np.random.randn(*input_shape).astype(np.float32)

    """
    When: Create a pure onnx model with sim.to_onnx_qdq()
    """
    sim.compute_encodings([{"input": input}])

    (out_sim,) = sim.session.run(None, {"input": input})

    onnx_qdq_model = sim.to_onnx_qdq(prequantize_constants=prequantize_constants)

    """
    Then: Onnx QDQ model should contain as many DequantizeLinear as the number of of enabled QcQuantizers
    """
    num_dq = len(
        [
            node
            for node in onnx_qdq_model.graph.node
            if node.op_type == "DequantizeLinear"
        ]
    )
    expected_num_dq = sum(
        # LPBQ quantizer is mapped to two DequantizeLinears when exported
        2 if isinstance(qtzr._scale_quantizer, LPBQScaleQuantizer) else 1
        for qtzr in sim.qc_quantize_op_dict.values()
        if qtzr.enabled
        and (qtzr.data_type == QuantizationDataType.int or qtzr.bitwidth < 16)
    )
    assert num_dq == expected_num_dq

    """
    Then: Output of the pure onnx model should be equal to that of sim.session
    """
    # Allow off-by-1 error
    atol = 1 * sim.qc_quantize_op_dict["output"].get_encodings()[0].delta
    sess = ort.InferenceSession(onnx_qdq_model.SerializeToString())
    (out_onnx_qdq,) = sess.run(None, {"input": input})
    assert np.allclose(out_sim, out_onnx_qdq, atol=atol)


@pytest.mark.parametrize("lpbq", [True, False])
def test_to_onnx_qdq_1x1_conv_bq(tmp_dir, lpbq: bool):
    """
    When: Export onnx QDQ model for 1x1 Conv with blockwise quantization for weights
    Then: Output of the onnx QDQ model should be equal to that of sim.session
    """
    model = torch.nn.Sequential(
        torch.nn.Conv2d(in_channels=16, out_channels=8, kernel_size=1, bias=False)
    )
    dummy_input = torch.randn(1, 16, 100, 100)
    path = os.path.join(tmp_dir, "conv1x1.onnx")

    torch.onnx.export(
        model,
        dummy_input,
        path,
        input_names=["input"],
        output_names=["output"],
        dynamo=False,
    )

    sim = aimet_onnx.QuantizationSimModel(onnx.load(path))

    if lpbq:
        set_grouped_blockwise_quantization_for_weights(
            sim, "Conv", bitwidth=4, decompressed_bw=8, block_size=4
        )
    else:
        set_blockwise_quantization_for_weights(
            sim, "Conv", bitwidth=4, symmetric=True, block_size=4
        )

    sim.compute_encodings([{"input": dummy_input.numpy()}])
    onnx_qdq = sim.to_onnx_qdq()

    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess = ort.InferenceSession(onnx_qdq.SerializeToString(), sess_options=sess_options)
    (out_onnx,) = sess.run(None, {"input": dummy_input.numpy()})
    (out_sim,) = sim.session.run(None, {"input": dummy_input.numpy()})
    assert np.allclose(
        out_onnx,
        out_sim,
        atol=sim.qc_quantize_op_dict["output"].get_encodings()[0].delta,
    )


class TestDynamicWeightSymmetryMapping:
    def _assert_uint_activation(self, model: onnx.ModelProto):
        model = onnx.shape_inference.infer_shapes(model)

        dtypes = {
            val.name: val.type.tensor_type.elem_type
            for val in itertools.chain(
                model.graph.value_info,
                model.graph.input,
                model.graph.output,
            )
        }
        param_names = set(init.name for init in model.graph.initializer)
        activation_q_nodes = [
            node
            for node in model.graph.node
            if node.op_type == "QuantizeLinear"
            if node.input[0] not in param_names
        ]
        assert activation_q_nodes

        for q in activation_q_nodes:
            output_dtype = dtypes[q.output[0]]
            assert output_dtype in (
                onnx.TensorProto.UINT4,
                onnx.TensorProto.UINT8,
                onnx.TensorProto.UINT16,
                onnx.TensorProto.UINT32,
            )

    @pytest.mark.parametrize("default_symmetry", [True, False, None])
    @pytest.mark.parametrize("matmul_op_symmetry", [True, False, None])
    def test_dynamic_matmul_symmetry(self, default_symmetry, matmul_op_symmetry):
        model = models_for_tests.dynamic_matmul_model(batch_size=1)
        quantsim_config = {
            "defaults": {
                "ops": {"is_output_quantized": "True"},
                "params": {"is_quantized": "True"},
                "per_channel_quantization": "False",
                "strict_symmetric": "False",
                "unsigned_symmetric": "False",
            },
            "params": {},
            "op_type": {},
            "supergroups": [],
            "model_input": {"is_input_quantized": "True"},
            "model_output": {"is_output_quantized": "True"},
        }

        # Expected symmetry is
        #  - Default symmetry, if present
        #  - Op_Type param symmetry, if present
        expected_symmetry = False
        if default_symmetry is not None:
            quantsim_config["defaults"]["params"]["is_symmetric"] = str(
                default_symmetry
            )
            expected_symmetry = default_symmetry

        if matmul_op_symmetry is not None:
            op_symmetry = {
                "params": {"weight": {"is_symmetric": str(matmul_op_symmetry)}}
            }
            quantsim_config["op_type"]["MatMul"] = op_symmetry
            expected_symmetry = matmul_op_symmetry

        with tempfile.TemporaryDirectory() as tempdir:
            with open(os.path.join(tempdir, "quantsim_config.json"), "w") as f:
                json.dump(quantsim_config, f)

            sim = QuantizationSimModel(
                model,
                path=tempdir,
                config_file=os.path.join(tempdir, "quantsim_config.json"),
                default_activation_bw=16,
            )

            assert sim.qc_quantize_op_dict["/linear/Gemm_output_0"].enabled
            assert (
                sim.qc_quantize_op_dict["/linear/Gemm_output_0"].use_symmetric_encodings
                == expected_symmetry
            )

            """
            When: Export to onnx QDQ
            Then: All activation quantizers must be uint
            """
            sim.compute_encodings([make_dummy_input(sim.model.model)])
            onnx_qdq_model = sim.to_onnx_qdq(prequantize_constants=False)
            self._assert_uint_activation(onnx_qdq_model)

    @pytest.mark.parametrize("conv_transpose", [True, False])
    def test_dynamic_conv_symmetry(self, conv_transpose):
        model = models_for_tests.dynamic_conv_model(conv_transpose=conv_transpose)
        quantsim_config = {
            "defaults": {
                "ops": {"is_output_quantized": "True"},
                "params": {"is_quantized": "True", "is_symmetric": "True"},
                "per_channel_quantization": "False",
                "strict_symmetric": "False",
                "unsigned_symmetric": "False",
            },
            "params": {},
            "op_type": {},
            "supergroups": [],
            "model_input": {"is_input_quantized": "True"},
            "model_output": {"is_output_quantized": "True"},
        }

        with tempfile.TemporaryDirectory() as tempdir:
            with open(os.path.join(tempdir, "quantsim_config.json"), "w") as f:
                json.dump(quantsim_config, f)

            sim = QuantizationSimModel(
                model,
                path=tempdir,
                config_file=os.path.join(tempdir, "quantsim_config.json"),
                default_activation_bw=16,
            )

            assert sim.qc_quantize_op_dict["dynamic_conv.weight"].enabled
            assert sim.qc_quantize_op_dict[
                "dynamic_conv.weight"
            ].use_symmetric_encodings

            """
            When: Export to onnx QDQ
            Then: All activation quantizers must be uint
            """
            sim.compute_encodings([make_dummy_input(sim.model.model)])
            onnx_qdq_model = sim.to_onnx_qdq(prequantize_constants=False)
            self._assert_uint_activation(onnx_qdq_model)

    def test_dynamic_gemm_symmetry(self):
        model = models_for_tests.dynamic_gemm(in_channels=10, out_channels=10)
        quantsim_config = {
            "defaults": {
                "ops": {"is_output_quantized": "True"},
                "params": {"is_quantized": "True", "is_symmetric": "True"},
                "per_channel_quantization": "False",
                "strict_symmetric": "False",
                "unsigned_symmetric": "False",
            },
            "params": {},
            "op_type": {},
            "supergroups": [],
            "model_input": {"is_input_quantized": "True"},
            "model_output": {"is_output_quantized": "True"},
        }

        with tempfile.TemporaryDirectory() as tempdir:
            with open(os.path.join(tempdir, "quantsim_config.json"), "w") as f:
                json.dump(quantsim_config, f)

            sim = QuantizationSimModel(
                model,
                path=tempdir,
                config_file=os.path.join(tempdir, "quantsim_config.json"),
                default_activation_bw=16,
            )

            assert sim.qc_quantize_op_dict["weights"].enabled
            assert sim.qc_quantize_op_dict["weights"].use_symmetric_encodings

            """
            When: Export to onnx QDQ
            Then: All activation quantizers must be uint
            """
            sim.compute_encodings([make_dummy_input(sim.model.model)])
            onnx_qdq_model = sim.to_onnx_qdq(prequantize_constants=False)
            self._assert_uint_activation(onnx_qdq_model)

    @pytest.mark.skip
    def test_quantsim_create_speed(self):
        from onnx import helper, TensorProto

        model = models_for_tests.conv_relu_model()

        # Parameters
        graph = model.graph
        num_layers = 3000  # Number of Conv+Relu pairs to add
        input_shape = [1, 3, 224, 224]  # Example input shape
        conv_out_channels = 3
        kernel_shape = [3, 3]

        # Find last output tensor name
        last_output = graph.output[0].name

        for i in range(num_layers):
            # Conv weights
            weight_name = f"conv{i}_weight"
            weight_shape = [conv_out_channels, input_shape[1], *kernel_shape]
            weight_data = np.random.randn(*weight_shape).astype(np.float32)
            weight_tensor = helper.make_tensor(
                weight_name, TensorProto.FLOAT, weight_shape, weight_data.flatten()
            )
            graph.initializer.append(weight_tensor)

            # Conv node
            conv_output = f"conv{i}_out"
            conv_node = helper.make_node(
                "Conv",
                name=f"Conv_{i + 4}",
                inputs=[last_output, weight_name],
                outputs=[conv_output],
                kernel_shape=kernel_shape,
                pads=[1, 1, 1, 1],
                strides=[1, 1],
            )
            graph.node.append(conv_node)

            # Relu node
            relu_output = f"relu{i}_out"
            relu_node = helper.make_node(
                "Relu",
                name=f"Relu_{i + 4}",
                inputs=[conv_output],
                outputs=[relu_output],
            )
            graph.node.append(relu_node)

            last_output = relu_output
            input_shape = [1, conv_out_channels, input_shape[2], input_shape[3]]

        # Update graph output to last relu
        graph.output[0].name = last_output

        start_time = time.time()
        sim = QuantizationSimModel(model, param_type=int8, activation_type=int8)

        # qdq_model = sim.to_onnx_qdq()
        # onnx.save(qdq_model, "large_model_qdq.onnx")

        # Make all quantizers point to the same object
        quantizer = sim._get_enabled_quantizer("relu0_out")

        quant_dict = {}
        for i in range(1, num_layers):
            quant_dict[f"relu{i}_out"] = quantizer

        sim.set_quantizers(quant_dict)

        end_time = time.time()
        print(f"Execution time: {end_time - start_time:.6f} seconds")


def test_onnx_qdq_export_output_name_swapping():
    """
    Given:

                      +------------------> (output_0)
    x ---> Sigmoid ---+----> MaxPool ----> (output_1)
    """
    model = make_model(
        graph=onnx.helper.make_graph(
            name="model",
            nodes=[
                onnx.helper.make_node(
                    "Sigmoid",
                    name="Sigmoid",
                    inputs=["input"],
                    outputs=["output_0"],
                ),
                onnx.helper.make_node(
                    "AveragePool",
                    name="AveragePool",
                    inputs=["output_0"],
                    outputs=["output_1"],
                    kernel_shape=(3, 3),
                ),
            ],
            inputs=[
                onnx.helper.make_value_info(
                    "input",
                    onnx.helper.make_tensor_type_proto(
                        onnx.TensorProto.FLOAT, (1, 3, 224, 224)
                    ),
                )
            ],
            outputs=[
                onnx.helper.make_value_info(
                    "output_0",
                    onnx.helper.make_tensor_type_proto(
                        onnx.TensorProto.FLOAT, (1, 3, 224, 224)
                    ),
                ),
                onnx.helper.make_value_info(
                    "output_1",
                    onnx.helper.make_tensor_type_proto(
                        onnx.TensorProto.FLOAT, (1, 3, 222, 222)
                    ),
                ),
            ],
        )
    )
    onnx.checker.check_model(model)

    """
    When: Export to onnx QDQ
    """
    x = np.random.randn(1, 3, 224, 224).astype(np.float32)
    sim = QuantizationSimModel(model)
    sim.compute_encodings(lambda sess: sess.run(None, {"input": x}))
    onnx_qdq_model = sim.to_onnx_qdq(prequantize_constants=False)

    """
    Then: Exported model should look like this:

                                        +-------------------> (output_0)
            x -> QDQ -> Sigmoid -> QDQ -+-> AveragePool -> QDQ -> (output_1)


    NOT like this:

                                        +---> QDQ ----------> (output_0)
            x -> QDQ -> Sigmoid --------+-> AveragePool -> QDQ -> (output_1)
    """
    onnx_qdq_model = sim.to_onnx_qdq(prequantize_constants=False)

    # Assert all inputs/outputs of all nodes are associated with Q/DQ
    q_nodes = [
        node for node in onnx_qdq_model.graph.node if node.op_type == "QuantizeLinear"
    ]
    all_outputs = itertools.chain(
        *(
            node.output
            for node in onnx_qdq_model.graph.node
            if node.op_type not in ("QuantizeLinear", "DequantizeLinear")
        )
    )
    for output in all_outputs:
        assert any(output == q.input[0] for q in q_nodes)

    dq_nodes = [
        node for node in onnx_qdq_model.graph.node if node.op_type == "DequantizeLinear"
    ]
    all_inputs = itertools.chain(
        node.input[0]
        for node in onnx_qdq_model.graph.node
        if node.op_type not in ("QuantizeLinear", "DequantizeLinear")
    )
    for input in all_inputs:
        assert any(input == dq.output[0] for dq in dq_nodes)


@pytest.mark.parametrize(
    "model",
    (
        models_for_tests.single_residual_model(),  # ONNXModel
        models_for_tests.weight_matmul_model(),  # ModelProto
    ),
)
def test_quantsim_init_errors_with_quantized_models(model):
    sim = QuantizationSimModel(model)

    with pytest.raises(RuntimeError):
        QuantizationSimModel(sim.model.model)

    sim.compute_encodings([make_dummy_input(sim.model.model)])

    qdq_model = sim.to_onnx_qdq()

    with pytest.raises(RuntimeError):
        QuantizationSimModel(qdq_model)


@pytest.mark.parallel
@pytest.mark.parametrize("export_int32_bias_encodings", [False, True])
@pytest.mark.parametrize("prequantize_constants", [False, True])
@pytest.mark.parametrize(
    "param_type, activation_type",
    [
        (aimet_onnx.int4, aimet_onnx.int4),
        (aimet_onnx.int8, aimet_onnx.int8),
        (aimet_onnx.int8, aimet_onnx.int16),
    ],
)
@pytest.mark.parametrize(
    "model_factory",
    [
        partial(single_residual_model, opset_version=21),
        partial(transposed_conv_model, opset_version=21),
        partial(standalone_batchnorm, (1, 32, 4096, 10)),
        partial(standalone_batchnorm_constants, (1, 32, 4096, 10)),
        partial(standalone_instancenorm, (1, 32, 40960)),
        partial(standalone_layernorm, (1, 40960, 32)),
    ],
)
def test_from_onnx_qdq(
    model_factory,
    param_type,
    activation_type,
    prequantize_constants: bool,
    export_int32_bias_encodings: bool,
):
    """
    Given: onnx QDQ model exported from aimet QuantizationSimModel
    """
    sim = QuantizationSimModel(
        model_factory(),
        param_type=param_type,
        activation_type=activation_type,
        config_file="htp_v81",
    )
    input_name = sim.model.model.graph.input[0].name
    input_shape = tuple(
        dim.dim_value
        for dim in sim.model.model.graph.input[0].type.tensor_type.shape.dim
    )
    inputs = {input_name: np.random.randn(*input_shape).astype(np.float32)}

    sim.compute_encodings([inputs])
    output_scale = sim.qc_quantize_op_dict["output"].get_encodings()[0].delta

    qdq_model = sim.to_onnx_qdq(
        export_int32_bias=export_int32_bias_encodings,
        prequantize_constants=prequantize_constants,
    )

    """
    When: Create sim from onnx QDQ model
    Then: The new sim should be in same state as the original sim
    """
    sim_2 = QuantizationSimModel.from_onnx_qdq(
        sim.to_onnx_qdq(
            export_int32_bias=export_int32_bias_encodings,
            prequantize_constants=prequantize_constants,
        ),
        config_file="htp_v81",
        strict=True,
    )
    _assert_sim_equal(sim, sim_2)
    (out,) = sim.session.run(None, inputs)
    (out2,) = sim_2.session.run(None, inputs)
    assert np.allclose(out, out2, atol=output_scale)

    """
    When: Call compute_encodings with new sim
    Then: All states of the new sim should remain unchanged
    """
    sim_2.compute_encodings([{key: val * 2 for key, val in inputs.items()}])
    _assert_sim_equal(sim, sim_2)
    assert np.allclose(
        sim.session.run(None, inputs),
        sim_2.session.run(None, inputs),
        atol=output_scale,
    )

    """
    When: Export onnx QDQ from the new sim
    Then: The new onnx QDQ model should be in same state as the original onnx QDQ
    """
    qdq_model_2 = sim_2.to_onnx_qdq(
        export_int32_bias=export_int32_bias_encodings,
        prequantize_constants=prequantize_constants,
    )
    assert qdq_model.graph.input == qdq_model_2.graph.input
    assert qdq_model.graph.output == qdq_model_2.graph.output

    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess = ort.InferenceSession(
        qdq_model.SerializeToString(), sess_options=sess_options
    )
    sess_2 = ort.InferenceSession(
        qdq_model_2.SerializeToString(), sess_options=sess_options
    )

    assert np.allclose(sess.run(None, inputs), sess_2.run(None, inputs))


@pytest.mark.parallel
@pytest.mark.parametrize("prequantize_constants", [False, True])
@pytest.mark.parametrize("seed", range(10))
def test_from_onnx_qdq_lpbq(seed: int, prequantize_constants: bool):
    ort.set_seed(seed)
    np.random.seed(seed)

    model = standalone_gemm(in_channels=16, out_channels=16)
    sim = QuantizationSimModel(
        model,
        param_type="int4",
        activation_type="int16",
        config_file="htp_v81",
    )

    set_grouped_blockwise_quantization_for_weights(
        sim,
        op_types=("MatMul", "Conv", "Gemm"),
        bitwidth=4,
        decompressed_bw=8,
        block_size=4,
        strict=False,
    )

    input_shape = tuple(
        dim.dim_value
        for dim in sim.model.model.graph.input[0].type.tensor_type.shape.dim
    )
    input = np.random.randn(*input_shape).astype(np.float32)

    """
    When: Create a pure onnx model with sim.to_onnx_qdq()
    """
    sim.compute_encodings([{"input": input}])

    onnx_qdq_model = sim.to_onnx_qdq(prequantize_constants=prequantize_constants)

    """
    When: Create sim from onnx QDQ model
    Then: The new sim should be in same state as the original sim
    """
    sim_2 = QuantizationSimModel.from_onnx_qdq(
        sim.to_onnx_qdq(prequantize_constants=prequantize_constants),
        config_file="htp_v81",
        strict=True,
    )
    _assert_sim_equal(sim, sim_2)
    assert np.allclose(
        sim.session.run(None, {"input": input}),
        sim_2.session.run(None, {"input": input}),
    )

    """
    When: Call compute_encodings with new sim
    Then: All states of the new sim should remain unchanged
    """
    sim_2.compute_encodings([{"input": input * 2}])
    _assert_sim_equal(sim, sim_2)
    assert np.allclose(
        sim.session.run(None, {"input": input}),
        sim_2.session.run(None, {"input": input}),
    )

    """
    When: Export onnx QDQ from the new sim
    Then: The new onnx QDQ model should be in same state as the original onnx QDQ
    """
    onnx_qdq_model_2 = sim_2.to_onnx_qdq(prequantize_constants=prequantize_constants)

    assert onnx_qdq_model.graph.input == onnx_qdq_model_2.graph.input
    assert onnx_qdq_model.graph.output == onnx_qdq_model_2.graph.output

    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess = ort.InferenceSession(
        onnx_qdq_model.SerializeToString(), sess_options=sess_options
    )
    sess_2 = ort.InferenceSession(
        onnx_qdq_model_2.SerializeToString(), sess_options=sess_options
    )

    assert np.allclose(
        sess.run(None, {"input": input}),
        sess_2.run(None, {"input": input}),
    )


def _assert_sim_equal(sim_1: QuantizationSimModel, sim_2: QuantizationSimModel):
    assert len(sim_1.activation_names) == len(sim_2.activation_names)
    for key1, key2 in zip(
        sorted(sim_1.activation_names), sorted(sim_2.activation_names)
    ):
        assert key1 == key2 or key1 == key2 + "_qdq" or key2 == key1 + "_qdq"

    assert len(sim_1.param_names) == len(sim_2.param_names)
    for key1, key2 in zip(sorted(sim_1.param_names), sorted(sim_2.param_names)):
        assert key1 == key2 or key1 == key2 + "_qdq" or key2 == key1 + "_qdq"

    assert len(sim_1.qc_quantize_op_dict) == len(sim_2.qc_quantize_op_dict)
    for key1, key2 in zip(
        sorted(sim_1.qc_quantize_op_dict), sorted(sim_2.qc_quantize_op_dict)
    ):
        assert key1 == key2 or key1 == key2 + "_qdq" or key2 == key1 + "_qdq"

        qtzr_1 = sim_1.qc_quantize_op_dict[key1]
        qtzr_2 = sim_2.qc_quantize_op_dict[key2]

        assert type(qtzr_1) == type(qtzr_2)
        assert qtzr_1.enabled == qtzr_2.enabled
        assert qtzr_1.tensor_quantizer_params == qtzr_2.tensor_quantizer_params

        if not qtzr_1.enabled:
            continue

        e1 = EncodingBase.from_quantizer(qtzr_1)
        e2 = EncodingBase.from_quantizer(qtzr_2)

        assert type(e1) == type(e2)

        if isinstance(e1, AffineEncoding) and isinstance(e2, AffineEncoding):
            e1 = e1.to_unsigned()
            e2 = e2.to_unsigned()
            assert e1.allclose(e2)


def test_from_onnx_qdq_output_dtype():
    """
    Given: onnx QDQ model utilizing "output_dtype" attribute
    """
    model = make_model(
        opset_imports=[onnx.helper.make_operatorsetid("", 21)],
        graph=onnx.helper.make_graph(
            name="model",
            inputs=[
                onnx.helper.make_tensor_value_info(
                    "input", onnx.TensorProto.FLOAT, shape=[10, 10]
                )
            ],
            outputs=[
                onnx.helper.make_tensor_value_info(
                    "output", onnx.TensorProto.FLOAT, shape=[10, 10]
                )
            ],
            initializer=[
                onnx.numpy_helper.from_array(
                    np.array(0.1, dtype=np.float32), name="input_scale"
                ),
                onnx.numpy_helper.from_array(
                    np.array(5, dtype=np.uint8), name="input_zero_point"
                ),
                onnx.numpy_helper.from_array(
                    np.array(0.1, dtype=np.float32), name="output_scale"
                ),
            ],
            nodes=[
                onnx.helper.make_node(
                    "QuantizeLinear",
                    inputs=["input", "input_scale", "input_zero_point"],
                    outputs=["input_q"],
                    output_dtype=onnx.TensorProto.UINT8,
                    name="input_q",
                ),
                onnx.helper.make_node(
                    "DequantizeLinear",
                    inputs=["input_q", "input_scale", "input_zero_point"],
                    outputs=["input_qdq"],
                    name="input_dq",
                ),
                onnx.helper.make_node(
                    "Relu",
                    inputs=["input_qdq"],
                    outputs=["Relu_output_0"],
                    name="relu",
                ),
                onnx.helper.make_node(
                    "QuantizeLinear",
                    inputs=["Relu_output_0", "output_scale"],
                    outputs=["output_q"],
                    output_dtype=onnx.TensorProto.UINT8,
                    name="output_q",
                ),
                onnx.helper.make_node(
                    "DequantizeLinear",
                    inputs=["output_q", "output_scale"],
                    outputs=["output"],
                    name="output_dq",
                ),
            ],
        ),
    )
    onnx.checker.check_model(model, True)

    """
    When: Create sim from onnx QDQ and re-export to QDQ
    Then: Re-exported QDQ model should produce same output as the original model
    """
    model_2 = QuantizationSimModel.from_onnx_qdq(
        copy.deepcopy(model), strict=True
    ).to_onnx_qdq()
    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess = ort.InferenceSession(model.SerializeToString(), sess_options=sess_options)
    sess_2 = ort.InferenceSession(
        model_2.SerializeToString(), sess_options=sess_options
    )
    input = {"input": np.random.randn(10, 10).astype(np.float32)}
    assert np.equal(sess.run(None, input), sess_2.run(None, input)).all()


def test_from_onnx_qdq_split_op():
    model = model_with_split_matmul()
    sim = QuantizationSimModel(
        model,
        param_type="int8",
        activation_type="int8",
        config_file="htp_v81",
    )
    sim.compute_encodings([make_dummy_input(model)])

    """
    When: Create sim from onnx QDQ model
    Then: The new sim should be in same state as the original sim
    """
    sim_2 = QuantizationSimModel.from_onnx_qdq(
        sim.to_onnx_qdq(),
        config_file="htp_v81",
        strict=True,
    )
    _assert_sim_equal(sim, sim_2)


@pytest.mark.parallel
@pytest.mark.parametrize(
    "model_factory",
    [
        qdq_relu_cast_qdq,
        qdq_relu_identity_qdq,
        qdq_relu_transpose_qdq,
        transpose_multi_consumer,
        identity_tree,
        *(
            partial(
                split_qdq,
                split_input_quantized=True,
                mul_input_quantized=arg0,
                mul_output_quantized=arg1,
                reshape_input_quantized=arg2,
                reshape_output_quantized=arg3,
            )
            for arg0, arg1, arg2, arg3 in itertools.product([True, False], repeat=4)
        ),
        *(
            partial(
                concat_qdq,
                mul_input_quantized=arg0,
                mul_output_quantized=arg1,
                reshape_input_quantized=arg2,
                reshape_output_quantized=arg3,
                concat_output_quantized=True,
            )
            for arg0, arg1, arg2, arg3 in itertools.product([True, False], repeat=4)
        ),
    ],
)
@pytest.mark.parametrize("tie_encodings", [False, True])
def test_from_onnx_qdq_encoding_delegation(
    model_factory: Callable[[], tuple[onnx.ModelProto, tuple[float, ...]]],
    tie_encodings: bool,
):
    """
    Given: Model with output encodings delegatable to input quantizers
    When: Create sim from onnx QDQ model
    Then: Should be able to create sim without errors
    """
    qdq_model, output_scales = model_factory()

    with _apply_constraints(tie_encodings):
        sim = QuantizationSimModel.from_onnx_qdq(model_factory()[0], strict=True)

    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess = ort.InferenceSession(
        qdq_model.SerializeToString(), sess_options=sess_options
    )

    sess_exported = ort.InferenceSession(
        sim.to_onnx_qdq().SerializeToString(), sess_options=sess_options
    )

    for _ in range(10):
        input = make_dummy_input(qdq_model)
        out = sess_exported.run(None, input)
        out_expected = sess.run(None, input)
        assert len(output_scales) == len(out) == len(out_expected)
        for out_i, out_expected_i, out_scale in zip(out, out_expected, output_scales):
            assert np.allclose(out_i, out_expected_i, atol=out_scale)


def test_from_onnx_qdq_with_back_to_back_qdq_pairs():
    """
    Given: QDQ model with back-to-back Q->DQ->Q->DQ pattern where both Q-DQ pairs
           have the same quantization parameters

    Pattern: input -> Q1 -> DQ1 -> Q2 -> DQ2 -> Relu -> Q3 -> DQ3 -> output

    When: Load the model using from_onnx_qdq
    Then: The duplicate Q->DQ pair (DQ1->Q2) should be removed during optimization,
          and the resulting sim should produce correct outputs
    """
    qdq_model, (output_scale,) = back_to_back_qdq_pairs()

    # Count Q/DQ nodes before loading
    q_nodes_before = sum(
        1 for n in qdq_model.graph.node if n.op_type == "QuantizeLinear"
    )
    dq_nodes_before = sum(
        1 for n in qdq_model.graph.node if n.op_type == "DequantizeLinear"
    )

    # Verify the model has back-to-back Q-DQ pairs (3 Q nodes, 3 DQ nodes)
    assert q_nodes_before == 3, f"Expected 3 QuantizeLinear nodes, got {q_nodes_before}"
    assert dq_nodes_before == 3, (
        f"Expected 3 DequantizeLinear nodes, got {dq_nodes_before}"
    )

    # Run the original QDQ model
    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess_original = ort.InferenceSession(
        qdq_model.SerializeToString(), sess_options=sess_options
    )

    # Load the QDQ model into sim (this should remove duplicate Q-DQ pairs)
    sim = QuantizationSimModel.from_onnx_qdq(qdq_model, strict=True)

    # Export back to QDQ model
    qdq_model_exported = sim.to_onnx_qdq()

    # Verify that the duplicate Q-DQ pair was removed
    # Original: Q1 -> DQ1 -> Q2 -> DQ2 -> Relu -> Q3 -> DQ3 (3 Q, 3 DQ)
    # After optimization: Q1 -> DQ2 -> Relu -> Q3 -> DQ3 (2 Q, 2 DQ)
    q_nodes_after = sum(
        1 for n in qdq_model_exported.graph.node if n.op_type == "QuantizeLinear"
    )
    dq_nodes_after = sum(
        1 for n in qdq_model_exported.graph.node if n.op_type == "DequantizeLinear"
    )

    assert q_nodes_after == 2, (
        f"Expected 2 QuantizeLinear nodes after optimization, got {q_nodes_after}"
    )
    assert dq_nodes_after == 2, (
        f"Expected 2 DequantizeLinear nodes after optimization, got {dq_nodes_after}"
    )

    # Run the exported QDQ model
    sess_exported = ort.InferenceSession(
        qdq_model_exported.SerializeToString(), sess_options=sess_options
    )

    # Verify outputs match within tolerance
    for _ in range(10):
        input_data = {"input": np.random.randn(1, 3, 224, 224).astype(np.float32)}
        (out_original,) = sess_original.run(None, input_data)
        (out_exported,) = sess_exported.run(None, input_data)
        assert np.allclose(out_original, out_exported, atol=output_scale)


@pytest.mark.parallel
@pytest.mark.parametrize(
    "model_factory",
    [
        qdq_relu_cast_qdq,
        qdq_relu_identity_qdq,
        qdq_relu_transpose_qdq,
        transpose_multi_consumer,
        identity_tree,
        *(
            partial(
                split_qdq,
                split_input_quantized=arg0,
                mul_input_quantized=arg1,
                mul_output_quantized=arg2,
                reshape_input_quantized=arg3,
                reshape_output_quantized=arg4,
            )
            for arg0, arg1, arg2, arg3, arg4 in itertools.product(
                [True, False], repeat=5
            )
        ),
        *(
            partial(
                concat_qdq,
                mul_input_quantized=arg0,
                mul_output_quantized=arg1,
                reshape_input_quantized=arg2,
                reshape_output_quantized=arg3,
                concat_output_quantized=arg4,
            )
            for arg0, arg1, arg2, arg3, arg4 in itertools.product(
                [True, False], repeat=5
            )
        ),
    ],
)
@pytest.mark.parametrize("tie_encodings", [False, True])
@pytest.mark.parametrize("strict", [False, True])
def test_from_onnx_qdq_excess_encodings(
    model_factory: Callable[[], tuple[onnx.ModelProto, tuple[float, ...]]],
    tie_encodings: bool,
    strict: bool,
):
    """
    Given: Arbitrary onnx QDQ model
    When: Create sim from onnx QDQ model
    Then: Should either throw NotImplementedError or create quantsim successfully
    """
    qdq_model, _ = model_factory()

    try:
        with _apply_constraints(tie_encodings):
            sim = QuantizationSimModel.from_onnx_qdq(qdq_model, strict=strict)
    except NotImplementedError:
        if strict:
            # In strict mode, it is expected to raise error
            # if the model has excess encodings that cannot be loaded.
            return
        else:
            # Non-strict model should never raise error
            raise

    if not strict:
        return

    # Strict mode. Strictly verify equivalence with the input model
    qdq_model, output_scales = model_factory()
    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess = ort.InferenceSession(
        qdq_model.SerializeToString(), sess_options=sess_options
    )

    sess_exported = ort.InferenceSession(
        sim.to_onnx_qdq().SerializeToString(), sess_options=sess_options
    )

    for _ in range(10):
        input = make_dummy_input(qdq_model)
        out = sess_exported.run(None, input)
        out_expected = sess.run(None, input)
        assert len(output_scales) == len(out) == len(out_expected)
        for out_i, out_expected_i, out_scale in zip(out, out_expected, output_scales):
            assert np.allclose(out_i, out_expected_i, atol=out_scale)


@pytest.mark.skip_on_windows_amd64(
    "insufficient disk for large ONNX export on Windows AMD64 runner"
)
@pytest.mark.parametrize("input_model_opset", [13, 18, 20])
def test_to_onnx_qdq_large_model(tmp_dir, input_model_opset):
    seed = 200
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    with torch.no_grad():
        path = os.path.join(tmp_dir, "model.onnx")
        model = torch.nn.Sequential(
            torch.nn.Linear(2**14, 2**14, bias=False),  # 0.25B parameters = 1GB
            torch.nn.Linear(2**14, 2**14, bias=False),  # 0.25B parameters = 1GB
        )
        torch.onnx.export(
            model,
            torch.zeros(1, 2**14),
            path,
            input_names=["input"],
            output_names=["output"],
            opset_version=input_model_opset,
            dynamo=False,
        )

        """
        Given: Model that exceeds 2GB, exported at an explicit opset below the
               int4/int16 minimum (21), so QDQ export must upgrade the opset.
        """
        model = onnx.load_model(path, load_external_data=True)
        assert model.opset_import[0].version == input_model_opset
        sim = QuantizationSimModel(
            model,
            param_type=aimet_onnx.int4,
            activation_type=aimet_onnx.int16,
        )
        input = np.random.randn(1, 2**14).astype(np.float32)
        sim.compute_encodings([{"input": input}])

        for constants_flag in [True, False]:
            """
            When: Export large model to onnx QDQ
            Then:
              1. Opset is upgraded to 21
              2. Upgrade takes the ONNX C API fallback only below onnxscript's supported minimum
              3. Output of the pure onnx model should be equal to that of sim.session
            """
            with patch(
                "onnxscript.version_converter._c_api_utils.call_onnx_api",
                wraps=onnxscript_c_api.call_onnx_api,
            ) as c_api:
                qdq_model = sim.to_onnx_qdq(prequantize_constants=constants_flag)

            assert qdq_model.opset_import[0].version == 21
            assert c_api.called == (input_model_opset < ONNXSCRIPT_MIN_OPSET)

            onnx.save_model(
                qdq_model,
                os.path.join(tmp_dir, "model_qdq.onnx"),
                save_as_external_data=True,
            )

            sess_options = ort.SessionOptions()
            sess_options.graph_optimization_level = (
                ort.GraphOptimizationLevel.ORT_DISABLE_ALL
            )
            sess = ort.InferenceSession(
                os.path.join(tmp_dir, "model_qdq.onnx"),
                sess_options=sess_options,
            )

            (out_onnx_qdq,) = sess.run(None, {"input": input})
            (out_sim,) = sim.session.run(None, {"input": input})

            atol = sim.qc_quantize_op_dict["output"].get_encodings()[0].delta
            assert np.allclose(out_sim, out_onnx_qdq, atol=atol)


@pytest.mark.parametrize(
    "model_factory",
    [
        partial(standalone_gemm, in_channels=64, out_channels=64, opset_version=11),
        partial(
            standalone_batchnorm_constants,
            input_shape=(1, 3, 100, 100),
            opset_version=11,
        ),
    ],
)
@pytest.mark.parametrize("save_as_external_data", [False, True])
def test_convert_version_with_external_weights(
    model_factory, save_as_external_data, tmp_dir
):
    model = model_factory()
    input = make_dummy_input(model)
    model_path = str(os.path.join(tmp_dir, "model.onnx"))

    onnx.save_model(
        model,
        model_path,
        save_as_external_data=save_as_external_data,
        size_threshold=0,
        convert_attribute=True,
    )
    external_data = {
        tensor.name: tensor.external_data[:]
        for tensor in _get_all_tensors(model)
        if uses_external_data(tensor)
    }

    sess_1 = ort.InferenceSession(model_path)
    (out_1,) = sess_1.run(None, input)

    """
    When: _convert_version_with_external_weights
    Then:
      1. Converted model must preserve the same external_data field in all tensors
      2. Converted model should produce the same output as the original
    """
    model = _convert_version_with_external_weights(model, 21)
    assert external_data == {
        tensor.name: tensor.external_data[:]
        for tensor in _get_all_tensors(model)
        if uses_external_data(tensor)
    }
    sess_2 = ort.InferenceSession(model_path)
    (out_2,) = sess_2.run(None, input)

    assert np.all(out_1 == out_2)


@pytest.mark.parametrize("source_opset", [11, 18])
@pytest.mark.parametrize("save_as_external_data", [False, True])
def test_convert_version_ir_with_external_weights(
    source_opset, save_as_external_data, tmp_dir
):
    """
    Given: Model at source_opset with large weights in external data
    When: _convert_version_ir upgrades the IR model to opset 21 and it is saved
    Then:
      1. Source opset 11 takes the ONNX C API fallback; 18 is converted by onnxscript
      2. Converted model is at opset 21 and keeps its external-data references
      3. Converted model produces the same output as the original
    """
    model = standalone_gemm(in_channels=64, out_channels=64, opset_version=source_opset)
    input = make_dummy_input(model)
    model_path = str(os.path.join(tmp_dir, "model.onnx"))
    converted_path = str(os.path.join(tmp_dir, "converted.onnx"))

    onnx.save_model(
        model,
        model_path,
        save_as_external_data=save_as_external_data,
        size_threshold=0,
        convert_attribute=True,
    )
    sess_1 = ort.InferenceSession(model_path)
    (out_1,) = sess_1.run(None, input)

    ir_model = onnx_ir.load(model_path)
    with patch(
        "onnxscript.version_converter._c_api_utils.call_onnx_api",
        wraps=onnxscript_c_api.call_onnx_api,
    ) as c_api:
        _convert_version_ir(ir_model, 21)
    assert c_api.called == (source_opset < ONNXSCRIPT_MIN_OPSET)

    assert ir_model.graph.opset_imports[""] == 21
    onnx_ir.save(
        ir_model,
        converted_path,
        external_data=os.path.basename(converted_path) + ".data"
        if save_as_external_data
        else None,
        size_threshold_bytes=0,
    )
    converted = onnx.load_model(converted_path, load_external_data=False)
    assert converted.opset_import[0].version == 21
    assert any(uses_external_data(t) for t in _get_all_tensors(converted)) == (
        save_as_external_data
    )

    sess_2 = ort.InferenceSession(converted_path)
    (out_2,) = sess_2.run(None, input)
    assert np.all(out_1 == out_2)


def test_output_split(tmp_path: pathlib.Path):
    """
    Given:
      Model with an output that is split into multiple consumers:
      Op1 ------+-----------> (output)
                |
                +---> Op2 --> ...
    When: Export to onnx QDQ
    Then: Should export successfully as below
      Op1 ---> QDQ ---------> (output)
                |
                +---> Op2 --> ...
    """

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(10, 10)
            self.softmax = torch.nn.Softmax()

        def forward(self, x):
            y = self.linear(x)
            return y, self.softmax(y)

    model = Model()
    x = torch.randn(100, 10)
    torch.onnx.export(
        model,
        x,
        tmp_path / "model.onnx",
        input_names=["input"],
        output_names=["output_0", "output_1"],
        dynamo=False,
    )

    model = onnx.load(tmp_path / "model.onnx")
    sim = QuantizationSimModel(model)
    sim.compute_encodings([{"input": x.numpy()}])
    qdq_model = sim.to_onnx_qdq()

    consumers = defaultdict(list)
    for node in qdq_model.graph.node:
        for input in node.input:
            consumers[input].append(node)

    gemm = next(node for node in qdq_model.graph.node if node.op_type == "Gemm")
    (gemm_output_q,) = consumers[gemm.output[0]]
    (gemm_output_dq,) = consumers[gemm_output_q.output[0]]

    softmax = next(node for node in qdq_model.graph.node if node.op_type == "Softmax")
    (softmax_output_q,) = consumers[softmax.output[0]]
    (softmax_output_dq,) = consumers[softmax_output_q.output[0]]

    assert (
        gemm_output_dq.output[0] == softmax.input[0] == qdq_model.graph.output[0].name
    )
    assert softmax_output_dq.output[0] == qdq_model.graph.output[1].name


def test_non_unique_node_names():
    """
    When: Create quantsim with a model with non-unique node names
    Then: Node names should be deduplicated
    """
    model = build_dummy_model()

    for node in model.graph.node:
        node.name = "non_unique_name"

    sim = QuantizationSimModel(model)

    assert len(set(node.name for node in sim.model.model.graph.node)) == len(
        [node.name for node in sim.model.model.graph.node]
    )


@pytest.mark.parametrize(
    "do_constant_folding, out_channels",
    [(True, 8), (False, 8)],
)
def test_matmul_with_transposed_weight(do_constant_folding, out_channels):
    """
    When: MatMul weights can be either (I, O) or (O, I)
    Then: Channel and block axis should correspond the output and input channels of Linear
    """
    # 3D input will split the linear layer in MatMul + Add in ONNX graph.
    dummy_input = torch.randn(1, 2, 4)

    class LinearModel(torch.nn.Module):
        def __init__(self):
            super(LinearModel, self).__init__()
            self.linear = torch.nn.Linear(4, out_channels)

        def forward(self, x):
            x = self.linear(x)
            return x

    pt_model = LinearModel().eval()
    with tempfile.TemporaryDirectory() as tmpdir:
        model_path = os.path.join(tmpdir, "model.onnx")
        torch.onnx.export(
            pt_model,
            dummy_input,
            model_path,
            do_constant_folding=do_constant_folding,
            input_names=["input"],
            output_names=["output"],
            dynamo=False,
        )
        onnx_model = onnx.load_model(model_path)
        sim = QuantizationSimModel(onnx_model)
        for param_name in sim.param_names:
            qtzr = sim.qc_quantize_op_dict[param_name]
            tensor_shape = qtzr.tensor_quantizer_params.tensor_shape
            channel_axis = qtzr.tensor_quantizer_params.channel_axis
            assert tensor_shape[channel_axis] == out_channels


@pytest.mark.parametrize(
    "op_types",
    [["Conv"], ["Gemm"], ["Conv", "Gemm"]],
)
def test_set_lpbq_for_params(op_types):
    """
    When: Set param type after initialization
    Then: Param quantizers should update their bitwidth accordingly
    """
    model = models_for_tests.single_residual_model().model
    sim = QuantizationSimModel(
        model,
        param_type=aimet_onnx.int8,
        activation_type=aimet_onnx.int8,
    )
    first_conv = next(
        iter(op for op in sim.connected_graph.ordered_ops if op.type == "Conv")
    )
    set_lpbq_for_params(sim, bitwidth=4, block_size=8, op_types=op_types, strict=False)

    for op in sim.connected_graph.ordered_ops:
        # First conv weight is not divisible by block_size
        if op.type in op_types and op.name != first_conv.name:
            param_qtzr = sim.qc_quantize_op_dict[op.inputs[1].name]
            assert isinstance(param_qtzr._scale_quantizer, LPBQScaleQuantizer), (
                f"{op.name}"
            )
            assert param_qtzr.bitwidth == 4
            assert param_qtzr.quant_info.blockSize == 8
            assert param_qtzr._scale_quantizer.scale_bits == 4
        else:
            for inp in op.inputs:
                qtzr = sim.qc_quantize_op_dict.get(inp.name)
                if qtzr and qtzr.enabled:
                    assert qtzr._scale_quantizer is None
                    assert qtzr.bitwidth == 8
                    assert qtzr.quant_info.blockSize == 0


def test_set_lpbq_for_params_by_op():
    model = models_for_tests.conv_matmul_model()
    sim = QuantizationSimModel(
        copy.deepcopy(model),
        param_type=aimet_onnx.int8,
        activation_type=aimet_onnx.int8,
    )
    """
    When: Pass op_types argument to set_lpbq_for_params
    Then: Only params of specified op types should be blockwise quantized
    """
    set_lpbq_for_params(sim, bitwidth=4, block_size=8, op_types=["Conv"])

    assert sim.qc_quantize_op_dict["conv1_weight"].quant_info.blockSize == 8
    assert sim.qc_quantize_op_dict["conv2_weight"].quant_info.blockSize == 8
    assert sim.qc_quantize_op_dict["matmul_weight"].quant_info.blockSize == 0

    """
    When: Pass op_types and nodes_to_exclude arguments to set_lpbq_for_params
    Then: Only params of specified op types not in nodes_to_exclude should be blockwise quantized
    """
    sim = QuantizationSimModel(
        copy.deepcopy(model),
        param_type=aimet_onnx.int8,
        activation_type=aimet_onnx.int8,
    )
    set_lpbq_for_params(
        sim, bitwidth=2, block_size=8, op_types=["Conv"], nodes_to_exclude=["conv2"]
    )
    assert sim.qc_quantize_op_dict["conv1_weight"].quant_info.blockSize == 8
    assert sim.qc_quantize_op_dict["conv2_weight"].quant_info.blockSize == 0
    assert sim.qc_quantize_op_dict["matmul_weight"].quant_info.blockSize == 0

    """
    When: Pass nodes_to_include argument to set_lpbq_for_params
    Then: Only params of ops specified in nodes_to_include should update their bitwidth
    """
    sim = QuantizationSimModel(
        copy.deepcopy(model),
        param_type=aimet_onnx.int8,
        activation_type=aimet_onnx.int8,
    )
    set_lpbq_for_params(sim, bitwidth=4, block_size=8, nodes_to_include=["matmul"])

    assert sim.qc_quantize_op_dict["matmul_weight"].quant_info.blockSize == 8
    assert sim.qc_quantize_op_dict["conv1_weight"].quant_info.blockSize == 0
    assert sim.qc_quantize_op_dict["conv2_weight"].quant_info.blockSize == 0

    # Weight of specified layers not divisible by block_size
    with pytest.raises(ValueError):
        set_lpbq_for_params(
            sim, bitwidth=4, block_size=7, nodes_to_include=["conv1", "conv2"]
        )

    with pytest.raises(ValueError):
        set_lpbq_for_params(
            sim,
            bitwidth=4,
            block_size=8,
            op_types=["MatMul"],
            nodes_to_include=["conv1"],
        )

    with pytest.raises(ValueError):
        set_lpbq_for_params(sim, bitwidth=4, block_size=8)

    with pytest.raises(ValueError):
        set_lpbq_for_params(
            sim,
            bitwidth=4,
            block_size=8,
            nodes_to_include=["conv1"],
            nodes_to_exclude=["conv2"],
        )

    with pytest.raises(TypeError):
        set_lpbq_for_params(
            sim, bitwidth=4, block_size=8, nodes_to_include=["conv1"], strict=True
        )

    with pytest.raises(TypeError):
        set_lpbq_for_params(sim, bitwidth=4, block_size=8, unsupported_arg=True)


def test_set_param_type():
    """
    When: Set param type after initialization
    Then: Param quantizers should update their bitwidth accordingly
    """
    model = models_for_tests.single_residual_model().model
    sim = QuantizationSimModel(
        model,
        param_type=aimet_onnx.int8,
        activation_type=aimet_onnx.int8,
    )

    set_param_type(sim, aimet_onnx.int2, shift_zero_point=True)

    for param_name in sim.param_names:
        qtzr = sim.qc_quantize_op_dict[param_name]
        if not qtzr.enabled:
            continue
        assert qtzr.bitwidth == 2
        assert qtzr.data_type == QuantizationDataType.int
        assert qtzr.get_zero_point_shift() == 0.5

    set_param_type(sim, "float16")

    for param_name in sim.param_names:
        qtzr = sim.qc_quantize_op_dict[param_name]
        if not qtzr.enabled:
            continue
        assert qtzr.bitwidth == 16
        assert qtzr.data_type == QuantizationDataType.float
        assert qtzr.get_zero_point_shift() == 0.0

    for act_name in sim.activation_names:
        qtzr = sim.qc_quantize_op_dict[act_name]
        if not qtzr.enabled:
            continue
        assert qtzr.bitwidth == 8
        assert qtzr.data_type == QuantizationDataType.int
        assert qtzr.get_zero_point_shift() == 0.0

    with pytest.raises(ValueError):
        set_param_type(sim, aimet_onnx.int4, shift_zero_point=True)


def test_set_param_type_by_op():
    model = models_for_tests.conv_matmul_model()
    sim = QuantizationSimModel(
        model,
        param_type=aimet_onnx.int8,
        activation_type=aimet_onnx.int8,
    )
    """
    When: Pass op_types argument to set_param_type
    Then: Only params of specified op types should update their bitwidth
    """
    set_param_type(sim, "int4", op_types=["Conv"])

    assert sim.qc_quantize_op_dict["conv1_weight"].bitwidth == 4
    assert sim.qc_quantize_op_dict["conv2_weight"].bitwidth == 4
    assert sim.qc_quantize_op_dict["matmul_weight"].bitwidth == 8

    """
    When: Pass op_types and nodes_to_exclude arguments to set_param_type
    Then: Only params of specified op types not in nodes_to_exclude should update their bitwidth
    """
    set_param_type(sim, "int2", op_types=["Conv"], nodes_to_exclude=["conv2"])

    assert sim.qc_quantize_op_dict["conv1_weight"].bitwidth == 2
    assert sim.qc_quantize_op_dict["conv2_weight"].bitwidth == 4
    assert sim.qc_quantize_op_dict["matmul_weight"].bitwidth == 8

    """
    When: Pass nodes_to_include argument to set_param_type
    Then: Only params of ops specified in nodes_to_include should update their bitwidth
    """
    set_param_type(sim, "float16", nodes_to_include=["matmul"])

    assert sim.qc_quantize_op_dict["matmul_weight"].bitwidth == 16
    assert (
        sim.qc_quantize_op_dict["matmul_weight"].data_type == QuantizationDataType.float
    )
    assert sim.qc_quantize_op_dict["conv1_weight"].bitwidth == 2
    assert sim.qc_quantize_op_dict["conv2_weight"].bitwidth == 4

    # Raise for invalid argument combination
    with pytest.raises(ValueError):
        set_param_type(
            sim, aimet_onnx.int8, op_types=["MatMul"], nodes_to_include=["conv1"]
        )

    # Raise for invalid argument combination
    with pytest.raises(ValueError):
        set_param_type(
            sim, aimet_onnx.int8, nodes_to_include=["conv1"], nodes_to_exclude=["conv2"]
        )

    # Raise for unsupported arg
    with pytest.raises(TypeError):
        set_param_type(sim, aimet_onnx.int8, unsupported_arg=True)

    # Raise for unsupported param_type
    with pytest.raises(TypeError):
        set_param_type(sim, 8)


def test_set_param_type_non_strict_skips_incompatible_qspec():
    model = models_for_tests.conv_matmul_model()
    sim = QuantizationSimModel(
        model,
        param_type=aimet_onnx.int8,
        activation_type=aimet_onnx.int8,
    )
    spec = QSpec.lpbq(aimet_onnx.int4, block_size=64)

    with pytest.raises(ValueError, match="not divisible by block size"):
        set_param_type(sim, spec, op_types="Conv")

    set_param_type(
        sim,
        spec,
        op_types="Conv",
        strict=False,
    )

    quantizer = sim.qc_quantize_op_dict["conv1_weight"]
    assert quantizer.precision() == aimet_onnx.int8
    assert quantizer.quant_info.blockSize == 0
    assert quantizer._scale_quantizer is None


@pytest.mark.parametrize(
    "spec",
    [
        aimet_onnx.QSpec.lpbq("int4", 4, 4),
        aimet_onnx.QSpec.blockwise("int2", 4, symmetric=True, shift_zero_point=True),
        aimet_onnx.QSpec.per_channel("int2"),
        aimet_onnx.QSpec.per_tensor("int16"),
        aimet_onnx.QSpec(aimet_onnx.int4),
        aimet_onnx.QSpec(None, Blockwise(4)),
    ],
)
def test_set_param_type_with_qspec(spec):
    model = models_for_tests.conv_matmul_model()
    sim = QuantizationSimModel(
        model,
        param_type=aimet_onnx.int8,
        activation_type=aimet_onnx.int8,
    )
    node_to_weight_dict = {
        "matmul": "matmul_weight",
        "conv1": "conv1_weight",
        "conv2": "conv2_weight",
    }

    granularity_to_encoding_type = {
        LPBQ: EncodingType.LPBQ,
        Blockwise: EncodingType.PER_BLOCK,
        PerChannel: EncodingType.PER_CHANNEL,
        PerTensor: EncodingType.PER_TENSOR,
    }

    """
    When: Call set_param_type with QSpec input
    Then: 1) All non-None attributes of QSpec are applied to the quantizer configuration
          2) All None attributes of QSpec are left as-is
    """
    expected_enc_type = granularity_to_encoding_type.get(
        type(spec.granularity), EncodingType.PER_CHANNEL
    )
    expected_precision = spec.dtype if spec.dtype else int8
    expected_symmetry = spec.symmetric if spec.symmetric is not None else True
    expected_zp_shift = 0.5 if spec.shift_zero_point else 0.0
    expected_scale_quantizer = (
        None
        if not isinstance(spec.granularity, LPBQ)
        else LPBQScaleQuantizer(spec.granularity.scale_bits)
    )
    expected_block_size = (
        0
        if not isinstance(spec.granularity, Blockwise)
        else spec.granularity.block_size
    )

    set_param_type(
        sim,
        param_type=spec,
        nodes_to_include=node_to_weight_dict.keys(),
    )

    for weight_name in node_to_weight_dict.values():
        quantizer: QcQuantizeOp = sim.qc_quantize_op_dict[weight_name]
        assert quantizer.precision() == expected_precision
        assert quantizer._encoding_type() == expected_enc_type
        assert quantizer.use_symmetric_encodings == expected_symmetry
        assert quantizer.get_zero_point_shift() == expected_zp_shift
        assert quantizer._scale_quantizer == expected_scale_quantizer
        assert quantizer.quant_info.blockSize == expected_block_size

    """
    When: Call set_param_type with per-channel symmetric int8
    Then: (precision, granularity, symmetry, zero_point_shift) are configured
        correctly regardless of initial state
    """
    set_param_type(
        sim,
        param_type=QSpec.per_channel(int8, symmetric=True),
        nodes_to_include=node_to_weight_dict.keys(),
    )

    for weight_name in node_to_weight_dict.values():
        quantizer: QcQuantizeOp = sim.qc_quantize_op_dict[weight_name]
        assert quantizer.precision() == int8
        assert quantizer._encoding_type() == EncodingType.PER_CHANNEL
        assert quantizer.use_symmetric_encodings
        assert quantizer.get_zero_point_shift() == 0.0
        assert quantizer._scale_quantizer is None
        assert quantizer.quant_info.blockSize == 0

    """
    When: call set_param_type with QSpec and zero_point_shift
    Then: Error out
    """
    with pytest.raises(ValueError):
        set_param_type(sim, spec, shift_zero_point=True)


@pytest.mark.parametrize("force_activation_as", ["unsigned", "signed", None])
def test_activation_uint(tmp_path: pathlib.Path, force_activation_as: str | None):
    """
    Given: Model with symmetric activation encoding
    When: Export to onnx QDQ
    Then: All activation encodings in the exported onnx model should be uint
    """

    class Matmul(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(10, 10)

        def forward(self, x, y):
            output = torch.matmul(x, y)
            return self.linear(output)

    matmul = Matmul()
    torch.onnx.export(
        matmul,
        (torch.randn(1, 10), torch.randn(10, 10)),
        tmp_path / "matmul.onnx",
        input_names=["x", "y"],
        output_names=["output"],
        dynamo=False,
    )
    model = onnx.load(tmp_path / "matmul.onnx")

    dummy_input = make_dummy_input(model)
    sim = QuantizationSimModel(
        model, param_type=aimet_onnx.int8, activation_type=aimet_onnx.int16
    )

    sim.compute_encodings([dummy_input])

    sim.export(
        str(tmp_path),
        "matmul",
        encoding_version="2.0.0",
        export_int32_bias=True,
        force_activation_as=force_activation_as,
    )

    with open(tmp_path / "matmul.encodings", "r") as f:
        encodings = json.load(f)

    for enc in encodings["encodings"]:
        if enc["name"] == "linear.weight":
            expected_dtype = "int8"
        elif enc["name"] == "linear.bias":
            expected_dtype = "int32"
        elif force_activation_as == "unsigned":
            expected_dtype = "uint16"
        elif force_activation_as == "signed":
            expected_dtype = "int16"
        else:
            expected_dtype = "int16" if enc["name"] == "y" else "uint16"
        assert enc["output_dtype"] == expected_dtype, enc

    qdq_model = sim.to_onnx_qdq(force_activation_as=force_activation_as)
    onnx.checker.check_model(qdq_model)

    initializers = {init.name: init for init in qdq_model.graph.initializer}
    for node in qdq_model.graph.node:
        if node.op_type in ("QuantizeLinear", "DequantizeLinear"):
            zero_point = node.input[2]

            if node.input[0].startswith("linear.weight"):
                expected_dtype = onnx.TensorProto.INT8
            elif node.input[0].startswith("linear.bias"):
                expected_dtype = onnx.TensorProto.INT32
            elif force_activation_as == "unsigned":
                expected_dtype = onnx.TensorProto.UINT16
            elif force_activation_as == "signed":
                expected_dtype = onnx.TensorProto.INT16
            else:
                expected_dtype = (
                    onnx.TensorProto.INT16
                    if node.input[0] in ("y", "y_q")
                    else onnx.TensorProto.UINT16
                )

            assert initializers[zero_point].data_type == expected_dtype

    (out_1,) = sim.session.run(None, dummy_input)
    sess = ort.InferenceSession(qdq_model.SerializeToString())
    (out_2,) = sess.run(None, dummy_input)
    assert np.allclose(
        out_1, out_2, atol=sim.qc_quantize_op_dict["output"].get_encodings()[0].delta
    )


@pytest.mark.skip_on_windows_amd64(
    "torch.onnx.export fails for llama_rmsnorm_model on Windows AMD64"
)
@pytest.mark.skip_on_windows_arm64("transformers is not available on Windows ARM64")
@pytest.mark.cuda()
@pytest.mark.parametrize("providers", [CPU_PROVIDERS, CUDA_PROVIDERS])
@pytest.mark.parametrize(
    "model_factory",
    [
        lambda _: models_for_tests.model_with_transposed_and_non_transposed_gemm(),
        models_for_tests.llama_rmsnorm_model,
        models_for_tests.rmsnorm_model,
        partial(models_for_tests.rmsnorm_model, elementwise_affine=False),
        lambda _: models_for_tests.standalone_layernorm((10, 10, 10)),
        lambda _: models_for_tests.model_with_4d_matmul_weight(),
        lambda _: models_for_tests.model_with_split_matmul(),
        lambda _: models_for_tests.standalone_batchnorm((10, 10, 10, 10)),
        lambda _: models_for_tests.matmul_add_with_transpose(True, False),
        # lambda _: models_for_tests.matmul_add_with_transpose(False, False), # CUDA error
        lambda _: models_for_tests.matmul_add_with_transpose(True, True),
        lambda _: models_for_tests.matmul_add_with_transpose(False, True),
        lambda _: models_for_tests.matmul_bias_add_model(bias_first=False),
        lambda _: models_for_tests.matmul_bias_add_model(bias_first=True),
        lambda _: models_for_tests.layernorm_model(),
        lambda _: models_for_tests.simplifiable_model(),
        lambda _: models_for_tests.instance_norm_model().model,
    ],
)
def test_e2e_quantsim_with_fused_supergroups(model_factory, tmp_path, providers):
    model = model_factory(tmp_path)
    dummy_input = make_dummy_input(model)
    model = _fuse_all_supergroups(model)

    init_names = set(tensor.name for tensor in model.graph.initializer)
    supergroup_weights = set()
    supergroup_bias = set()
    supergroup_nodes = []
    for node in model.graph.node:
        if not is_fused_supergroup(node):
            continue
        supergroup_nodes.append(node)
        if node.op_type in ("Gemm", "LayerNormalization"):
            if len(node.input) > 1 and node.input[1] in init_names:
                supergroup_weights.add(node.input[1])
            if len(node.input) > 2 and node.input[2] in init_names:
                supergroup_bias.add(node.input[2])
    """
    When: Create a quantsim with a fused supergroup model
    """
    sim = QuantizationSimModel(
        model, param_type="int8", activation_type="int16", config_file="htp_v79"
    )
    """
    Then: 1) Compute encodings is successful
    """
    sim.compute_encodings([dummy_input])
    sim_out = sim.session.run(None, dummy_input)[0]
    """
    Then: 2) Supergroup weights and biases are correctly identified
    """
    assert supergroup_weights.issubset(set(sim.param_names))
    assert supergroup_bias.issubset(set(sim.param_names))
    """
    Then: 3) Supergroup nodes are correctly represented in connected graph
    """
    for node in supergroup_nodes:
        assert node.name in sim.connected_graph._ops
        cg_op = sim.connected_graph._ops[node.name]
        assert cg_op.type == node.op_type

        if cg_op.type in ("Gemm", "LayerNormalization"):
            assert len(cg_op.inputs) - 1 == len(cg_op.parameters)
    """
    When: Export sim with fused supergroups to QDQ
    Then: 1) QDQ model contains no aimet supergroup nodes
          2) QDQ model passes onnx checker
    """
    qdq_model = sim.to_onnx_qdq()
    assert not qdq_model.functions
    assert not _has_aimet_supergroups(qdq_model)
    onnx.checker.check_model(qdq_model)
    """
    Then: 3) QDQ model produces same output as sim.session within quantization error
    """
    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    qdq_sess = ort.InferenceSession(qdq_model.SerializeToString(), providers=providers)
    qdq_out = qdq_sess.run(None, dummy_input)[0]
    assert np.sum(np.square(qdq_out - sim_out)) / np.sum(np.square(sim_out)) < 1e-4
    """
    Then: 4) All quantizers that were enabled in the sim have corresponding QuantizeLinear nodes in the QDQ model
    """
    enabled_quantizers = set(
        name for name, qtzr in sim.qc_quantize_op_dict.items() if qtzr.enabled
    )
    quantizer_inputs = set(
        node.input[0].removesuffix("_updated")
        for node in qdq_model.graph.node
        if node.op_type == "QuantizeLinear"
    )
    assert enabled_quantizers.issubset(quantizer_inputs)
    """
    When: Export sim with fused supergroups to .onnx + .encoding
    Then: 1) Exported model contains no supergroup nodes
          2) Exported model passes onnx checker
          3) All encodings map to tensor names in the exported model
          4) All quantizers that were enabled in the sim have corresponding encodings in the exported encodings file
    """
    sim.export(tmp_path, "model", export_int32_bias=True, encoding_version="2.0.0")
    exported_model = onnx.load(os.path.join(tmp_path, "model.onnx"))
    with open(os.path.join(tmp_path, "model.encodings")) as f:
        encodings = json.load(f)

    assert not _has_aimet_supergroups(exported_model)
    onnx.checker.check_model(exported_model)
    model_tensor_names = (
        {tensor.name for tensor in exported_model.graph.initializer}
        | {tensor.name for tensor in exported_model.graph.input}
        | {t for node in exported_model.graph.node for t in node.output}
    )
    encoding_names = set(encoding["name"] for encoding in encodings["encodings"])
    assert encoding_names.issubset(model_tensor_names)
    assert enabled_quantizers.issubset(encoding_names)


def test_quantsim_with_large_split_length_input(tmp_path):
    model_path = os.path.join(tmp_path, "model.onnx")
    model = models_for_tests.make_split_concat_model()
    onnx.save(model, model_path, save_as_external_data=True)
    model = onnx.load(model_path, load_external_data=True)
    sim = QuantizationSimModel(model, providers=["CPUExecutionProvider"])
    sim.compute_encodings([aimet_onnx.utils.make_dummy_input(model)])
    sim.session.run(None, aimet_onnx.utils.make_dummy_input(model))
    sim.export(tmp_path, "model_quantized")
    qdq_model = sim.to_onnx_qdq()


@pytest.mark.parametrize(
    "op",
    [
        torch.cat,
        # torch.where,
        # torch.index_fill,
        # F.pad,
    ],
)
def test_multi_input_grid_equivariant_op_encoding_propagation(tmp_path, op):
    class Model(torch.nn.Module):
        def forward(self, *inputs):
            return op(*inputs)

    if op == torch.cat:
        x = torch.randn(5, 5)
        y = torch.randn(5, 5)
        inputs = ((x, y),)
        input_names = ["x", "y"]
        float_input_names = ["x", "y"]
    elif op is torch.where:
        x = torch.randn(5, 5) > 0
        y = torch.randn(5, 5)
        z = torch.randn(5, 5)
        inputs = (x, y, z)
        input_names = ["x", "y", "z"]
        float_input_names = ["y", "z"]
    elif op is torch.index_fill:
        x = torch.randn(5, 5)
        dim = 0
        index = torch.tensor([1, 3])
        value = 0.0
        inputs = (x, dim, index, value)
        input_names = ["x", "dim", "index", "value"]
        float_input_names = ["x", "val_15"]
    elif op is F.pad:
        x = torch.randn(5, 5)
        inputs = (x, (1, 1, 1, 1), "constant", 0.0)
        input_names = ["x"]
        float_input_names = ["x", "val_1"]
    else:
        raise ValueError(f"Unsupported op type: {op}")

    torch.onnx.export(
        Model(),
        inputs,
        tmp_path / "model.onnx",
        input_names=input_names,
        output_names=["output"],
        opset_version=21,
    )

    """
    When: Create quantsim with multi-input grid-equivariant op (e.g. Concat, Where)
           with tie_encodings enabled
    Then: All input/output quantizers should be tied
    """
    with _apply_constraints(True):
        sim = aimet_onnx.QuantizationSimModel(onnx.load(tmp_path / "model.onnx"))
        sim.compute_encodings([make_dummy_input(sim.model.model)])

    assert len(set(sim.qc_quantize_op_dict.values())) == 1

    """
    Given: Create quantsim with multi-input grid-equivariant op (e.g. Concat, Where)
           with tie_encodings disabled
    """
    with _apply_constraints(False):
        sim = aimet_onnx.QuantizationSimModel(onnx.load(tmp_path / "model.onnx"))
        sim.compute_encodings([make_dummy_input(sim.model.model)])

    def _export_and_get_encoding(sim):
        sim.export(
            str(tmp_path),
            "model",
            encoding_version="2.0.0",
        )
        with open(tmp_path / "model.encodings") as f:
            encodings = json.load(f)["encodings"]
        return encodings

    """
    When: Export without input quantizer
    Then: Output encoding should be propagated to inputs
    """
    try:
        for name in float_input_names:
            sim.qc_quantize_op_dict[name].enabled = False

        encodings = _export_and_get_encoding(sim)
        assert {e.pop("name") for e in encodings} == {*float_input_names, "output"}
        assert len(set(tuple(e.items()) for e in encodings)) == 1
    finally:
        for name in float_input_names:
            sim.qc_quantize_op_dict[name].enabled = True

    """
    When: Export without output quantizer
    Then: Input encodings should NOT be propagated to output
    """
    try:
        sim.qc_quantize_op_dict["output"].enabled = False
        encodings = _export_and_get_encoding(sim)
        assert {e.pop("name") for e in encodings} == {*float_input_names}
        assert len(set(tuple(e.items()) for e in encodings)) == len(float_input_names)
    finally:
        sim.qc_quantize_op_dict["output"].enabled = True

    """
    When: Export without output quantizer and with same encoding across all inputs
    Then: Input encodings should be propagated to output
    """
    try:
        sim.qc_quantize_op_dict["output"].enabled = False

        # Manually tie all input quantizers
        for name in float_input_names:
            sim.qc_quantize_op_dict[name] = sim.qc_quantize_op_dict[
                float_input_names[0]
            ]

        encodings = _export_and_get_encoding(sim)
        assert {e.pop("name") for e in encodings} == {*float_input_names, "output"}
        assert len(set(tuple(e.items()) for e in encodings)) == 1
    finally:
        sim.qc_quantize_op_dict["output"].enabled = True


class TestFp8OnnxQdqExport:
    """FP8 is exported as onnx::QuantizeLinear/DequantizeLinear with a float8 zero point."""

    @staticmethod
    def _session(qdq_model, optimization_level=None):
        # As in the int path (see test_to_onnx_qdq), disable graph optimization when
        # comparing against sim.session. FP8 needs it for a second reason: from
        # ORT_ENABLE_EXTENDED upward onnxruntime fuses QDQ pairs into integer kernels
        # such as QLinearConv, which reject float8 inputs.
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = (
            optimization_level or ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        )
        return ort.InferenceSession(
            qdq_model.SerializeToString(),
            providers=["CPUExecutionProvider"],
            sess_options=sess_options,
        )

    @pytest.mark.parametrize("precision", FP8_PRECISIONS)
    def test_fp8_export_runs_at_basic_graph_optimization(self, precision):
        """
        When: An exported FP8 graph is loaded at ORT_ENABLE_BASIC
        Then: It loads and still reproduces the sim exactly

        to_onnx_qdq() documents ORT_ENABLE_BASIC as the highest safe optimization level
        for FP8, so hold that promise to the level rather than only to DISABLE_ALL.
        """
        with _seeded_rng():
            model = build_dummy_model()
            dummy_input = make_dummy_input(model)
        sim = QuantizationSimModel(
            model,
            param_type=precision,
            activation_type=precision,
            quant_scheme="min_max",
            providers=CPU_PROVIDERS,
        )
        sim.compute_encodings([dummy_input])
        (expected,) = sim.session.run(None, dummy_input)

        sess = self._session(
            sim.to_onnx_qdq(),
            optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
        )
        (actual,) = sess.run(None, dummy_input)
        assert np.array_equal(actual, expected)

    @pytest.mark.parametrize("prequantize_constants", [False, True])
    @pytest.mark.parametrize(
        "precision, expected_elem_type",
        [
            ("float8e4m3fn", onnx.TensorProto.FLOAT8E4M3FN),
            ("float8e5m2", onnx.TensorProto.FLOAT8E5M2),
        ],
    )
    def test_fp8_export_matches_sim(
        self, precision, expected_elem_type, prequantize_constants
    ):
        """
        When: Export an FP8 sim to onnx QDQ
        Then: The exported graph runs and reproduces the sim's output exactly
        """
        with _seeded_rng():
            model = build_dummy_model()
            inputs = [make_dummy_input(model)]
        source_opset = next(
            opset.version for opset in model.opset_import if opset.domain == ""
        )
        assert source_opset < 19
        sim = QuantizationSimModel(
            model,
            param_type=precision,
            activation_type=precision,
            quant_scheme="min_max",
            providers=["CPUExecutionProvider"],
        )
        sim.compute_encodings(inputs)

        qdq_model = sim.to_onnx_qdq(prequantize_constants=prequantize_constants)
        onnx.checker.check_model(qdq_model)

        # FP8 QuantizeLinear/DequantizeLinear require opset >= 19
        onnx_opset = next(
            opset.version for opset in qdq_model.opset_import if opset.domain == ""
        )
        assert onnx_opset >= 19

        zero_points = [
            tensor
            for tensor in qdq_model.graph.initializer
            if tensor.name.endswith("_zero_point")
        ]
        assert zero_points
        assert all(tensor.data_type == expected_elem_type for tensor in zero_points)

        # Prequantized weights are stored as float8 tensors, not as float32 followed by
        # QuantizeLinear
        prequantized = [
            tensor
            for tensor in qdq_model.graph.initializer
            if tensor.name.endswith("_q")
        ]
        if prequantize_constants:
            assert prequantized
            assert all(
                tensor.data_type == expected_elem_type for tensor in prequantized
            )
        else:
            assert not prequantized

        sess = self._session(qdq_model)
        (expected,) = sim.session.run(None, inputs[0])
        (actual,) = sess.run(None, inputs[0])
        # FP8 quantize-dequantize is deterministic, so the graphs must match exactly
        assert np.array_equal(actual, expected)

    def test_fp8_export_preserves_format(self):
        """
        When: A sim is built with float8e5m2
        Then: Quantizers and the exported graph stay e5m2 rather than defaulting to e4m3fn

        (float, 8) cannot distinguish the two float8 formats, so a lossy round-trip
        through (data_type, bitwidth) would silently rewrite e5m2 as e4m3fn.
        """
        with _seeded_rng():
            model = build_dummy_model()
            dummy_input = make_dummy_input(model)
        sim = QuantizationSimModel(
            model,
            param_type="float8e5m2",
            activation_type="float8e5m2",
            quant_scheme="min_max",
            providers=["CPUExecutionProvider"],
        )
        assert {str(qtzr.precision()) for qtzr in sim.qc_quantize_op_dict.values()} == {
            "float8e5m2"
        }

        sim.compute_encodings([dummy_input])
        qdq_model = sim.to_onnx_qdq()
        zero_points = [
            tensor
            for tensor in qdq_model.graph.initializer
            if tensor.name.endswith("_zero_point")
        ]
        assert zero_points
        assert all(
            tensor.data_type == onnx.TensorProto.FLOAT8E5M2 for tensor in zero_points
        )

    @pytest.mark.parametrize("precision", FP8_PRECISIONS)
    @pytest.mark.parametrize("granularity", ["per_tensor", "per_channel", "blockwise"])
    def test_fp8_export_granularities_match_int(self, precision, granularity):
        """
        When: Export an FP8 sim whose weight quantizer is per-tensor, per-channel, or
              blockwise
        Then: The emitted encoding describes the same grid as the equivalent int8 sim,
              and the exported graph reproduces the sim exactly

        Blockwise is the case that regressed: the scale must stay multi-dimensional and
        block_size must be emitted, otherwise the encoding claims N per-channel scales
        along an axis of the wrong length.
        """
        # Export the source model at the highest opset this parameterization can require
        # (21 for blockwise QDQ). This test isolates encoding layout; automatic opset
        # conversion is covered by test_fp8_export_matches_sim.
        with _seeded_rng():
            model = onnx.version_converter.convert_version(
                single_residual_model().model, 21
            )
            dummy_input = make_dummy_input(model)
        # A 2-D weight: blockwise QDQ export requires the scale to broadcast against the
        # weight on every non-quantized axis, which a 4-D conv weight does not satisfy
        # (this holds for int8 too).
        param_name = "fc.weight"

        def build(param_type):
            sim = QuantizationSimModel(
                copy.deepcopy(model),
                param_type=param_type,
                activation_type=param_type,
                quant_scheme="min_max",
                providers=CPU_PROVIDERS,
            )
            qtzr = sim.qc_quantize_op_dict[param_name]
            if granularity == "per_tensor":
                qtzr.enable_per_channel_quantization(False)
            else:
                qtzr.enable_per_channel_quantization(True)
                qtzr._enable_blockwise_quantization(  # pylint: disable=protected-access
                    block_size=2 if granularity == "blockwise" else 0
                )
            expected_type = {
                "per_tensor": EncodingType.PER_TENSOR,
                "per_channel": EncodingType.PER_CHANNEL,
                "blockwise": EncodingType.PER_BLOCK,
            }[granularity]
            assert qtzr._encoding_type() == expected_type  # pylint: disable=protected-access
            sim.compute_encodings([dummy_input])
            return sim

        fp8_sim = build(precision)
        int_sim = build("int8")

        fp8_enc = EncodingBase.from_quantizer(
            fp8_sim.qc_quantize_op_dict[param_name]
        ).to_qnn_encoding_dict("2.0.0")
        int_enc = EncodingBase.from_quantizer(
            int_sim.qc_quantize_op_dict[param_name]
        ).to_qnn_encoding_dict("2.0.0")

        # Same grid layout as the integer path; only the dtype and values differ
        assert fp8_enc["output_dtype"] == precision
        assert fp8_enc.get("axis") == int_enc.get("axis")
        assert fp8_enc.get("block_size") == int_enc.get("block_size")
        assert np.array(fp8_enc["y_scale"]).shape == np.array(int_enc["y_scale"]).shape
        # Scaled floats never carry a zero point
        assert "y_zero_point" not in fp8_enc

        (expected,) = fp8_sim.session.run(None, dummy_input)
        qdq_model = fp8_sim.to_onnx_qdq()
        onnx.checker.check_model(qdq_model)
        (actual,) = self._session(qdq_model).run(None, dummy_input)
        assert np.array_equal(actual, expected)

    @pytest.mark.parametrize("precision", FP8_PRECISIONS)
    def test_fp8_blockwise_encodings_round_trip(self, precision):
        """
        When: Export blockwise FP8 encodings and load them back
        Then: The reloaded sim reproduces the original exactly

        Guards the load direction of the blockwise fix: from_qnn_encoding_dict must read
        block_size, and load_to must re-apply blockwise quantization.
        """
        with _seeded_rng():
            model = onnx.version_converter.convert_version(
                single_residual_model().model, 21
            )
            dummy_input = make_dummy_input(model)
        param_name = "fc.weight"

        def build(*, blockwise: bool):
            sim = QuantizationSimModel(
                copy.deepcopy(model),
                param_type=precision,
                activation_type=precision,
                quant_scheme="min_max",
                providers=CPU_PROVIDERS,
            )
            if blockwise:
                qtzr = sim.qc_quantize_op_dict[param_name]
                qtzr.enable_per_channel_quantization(True)
                qtzr._enable_blockwise_quantization(block_size=2)  # pylint: disable=protected-access
            return sim

        sim = build(blockwise=True)
        sim.compute_encodings([dummy_input])
        (expected,) = sim.session.run(None, dummy_input)

        with tempfile.TemporaryDirectory() as tmp_dir:
            sim.export(tmp_dir, "fp8_blockwise", encoding_version="2.0.0")
            encoding_path = os.path.join(tmp_dir, "fp8_blockwise.encodings")

            with open(encoding_path) as f:
                encodings = {e["name"]: e for e in json.load(f)["encodings"]}
            assert encodings[param_name]["block_size"] == 2

            reloaded = build(blockwise=False)
            reloaded_qtzr = reloaded.qc_quantize_op_dict[param_name]
            assert reloaded_qtzr.quant_info.blockSize == 0
            mismatches = load_encodings_to_sim(reloaded, encoding_path, strict=False)

        (mismatch,) = [info for info in mismatches if info.quantizer_name == param_name]
        assert mismatch.enc_type_mismatch == (
            EncodingType.PER_CHANNEL,
            EncodingType.PER_BLOCK.name,
        )
        assert reloaded_qtzr.quant_info.blockSize == 2

        (actual,) = reloaded.session.run(None, dummy_input)
        assert np.array_equal(actual, expected)


def _activation_quantizers(sim: QuantizationSimModel) -> dict:
    param_names = set(sim.param_names)
    return {
        name: qtzr
        for name, qtzr in sim.qc_quantize_op_dict.items()
        if name not in param_names and qtzr.enabled
    }


@pytest.mark.parametrize("force_activation_as", ["unsigned", "signed", None])
@pytest.mark.parametrize("act_symmetry", ["asymmetric", "symmetric"])
def test_reload_own_2_0_0_export_strict(tmp_path, force_activation_as, act_symmetry):
    """
    Given: A sim with int16 activations of the given symmetry and int32 bias export (the
           2.0.0 default), exported with encoding_version 2.0.0
    When: Load the encodings into an identically configured sim with strict=True
    Then: The load succeeds without mismatches, activation quantizers keep their symmetry
          settings, and the reloaded sim reproduces the original output exactly
    """
    with _seeded_rng():
        model = single_residual_model().model
        dummy_input = make_dummy_input(model)

    def build():
        sim = QuantizationSimModel(
            copy.deepcopy(model),
            activation_type="int16",
            quant_scheme="min_max",
            providers=CPU_PROVIDERS,
        )
        for qtzr in _activation_quantizers(sim).values():
            qtzr.use_symmetric_encodings = act_symmetry == "symmetric"
        return sim

    sim = build()
    sim.compute_encodings([dummy_input])
    (expected,) = sim.session.run(None, dummy_input)
    sim.export(
        tmp_path,
        "model",
        encoding_version="2.0.0",
        force_activation_as=force_activation_as,
    )

    reloaded = build()
    mismatches = load_encodings_to_sim(
        reloaded, str(tmp_path / "model.encodings"), strict=True
    )
    assert not mismatches

    for name, qtzr in _activation_quantizers(sim).items():
        reloaded_qtzr = reloaded.qc_quantize_op_dict[name]
        assert reloaded_qtzr.use_symmetric_encodings == qtzr.use_symmetric_encodings, (
            name
        )

    (actual,) = reloaded.session.run(None, dummy_input)
    assert np.array_equal(actual, expected)


def test_reload_2_0_0_asymmetric_into_symmetric_reports_mismatch(tmp_path):
    """
    Given: Asymmetric uint activation encodings exported with encoding_version 2.0.0
    When: Load them into a sim with symmetric activation quantizers
    Then: Quantizers whose grid isn't symmetric are reported as mismatched
    """
    with _seeded_rng():
        model = single_residual_model().model
        dummy_input = make_dummy_input(model)

    sim = QuantizationSimModel(
        copy.deepcopy(model), quant_scheme="min_max", providers=CPU_PROVIDERS
    )
    sim.compute_encodings([dummy_input])
    sim.export(tmp_path, "model", encoding_version="2.0.0")

    with open(tmp_path / "model.encodings") as f:
        encodings = {e["name"]: e for e in json.load(f)["encodings"]}

    symmetric_sim = QuantizationSimModel(
        copy.deepcopy(model), quant_scheme="min_max", providers=CPU_PROVIDERS
    )
    expected = set()
    for name, qtzr in _activation_quantizers(symmetric_sim).items():
        qtzr.use_symmetric_encodings = True
        zero_point = encodings[name].get("y_zero_point", 0)
        if zero_point not in (2**7, [2**7]):
            expected.add(name)
    assert expected

    mismatches = load_encodings_to_sim(
        symmetric_sim, str(tmp_path / "model.encodings"), strict=False
    )
    assert {
        info.quantizer_name for info in mismatches if info.is_symmetric_mismatch
    } == expected


@pytest.mark.parametrize("force_activation_as", ["signed", None])
def test_load_2_0_0_symmetric_into_asymmetric_stays_symmetric(
    tmp_path, force_activation_as
):
    """
    Given: Symmetric int16 activation encodings exported with encoding_version 2.0.0
    When: Load them with strict=False into an int8 sim with asymmetric activation quantizers
    Then: The quantizers become symmetric int16, since some ops (e.g. the second input of a
          16x16 MatMul) require symmetric int16 inputs
    """
    with _seeded_rng():
        model = single_residual_model().model
        dummy_input = make_dummy_input(model)

    sim = QuantizationSimModel(
        copy.deepcopy(model),
        activation_type="int16",
        quant_scheme="min_max",
        providers=CPU_PROVIDERS,
    )
    for qtzr in _activation_quantizers(sim).values():
        qtzr.use_symmetric_encodings = True
    sim.compute_encodings([dummy_input])
    sim.export(
        tmp_path,
        "model",
        encoding_version="2.0.0",
        force_activation_as=force_activation_as,
    )

    int8_sim = QuantizationSimModel(
        copy.deepcopy(model), quant_scheme="min_max", providers=CPU_PROVIDERS
    )
    load_encodings_to_sim(int8_sim, str(tmp_path / "model.encodings"), strict=False)

    for name in _activation_quantizers(sim):
        qtzr = int8_sim.qc_quantize_op_dict[name]
        assert qtzr.use_symmetric_encodings, name
        assert qtzr.bitwidth == 16, name


def test_to_onnx_qdq_leaves_sim_params_unchanged(tmp_dir):
    """
    Given: A calibrated sim
    When: to_onnx_qdq() is called, then the sim is exported
    Then: The sim's params, the connected graph's params, and the exported float model's
          params all still hold the original float values
    """
    model = single_residual_model().model
    sim = QuantizationSimModel(copy.deepcopy(model), providers=CPU_PROVIDERS)
    dummy_input = {"input": np.random.rand(1, 3, 32, 32).astype(np.float32)}
    sim.compute_encodings([dummy_input])
    initializers = sim.ir_model.graph.initializers
    names = [name for name in sim.param_names if name in initializers]
    products = sim.connected_graph.get_all_products()
    before = {name: initializers[name].const_value.numpy().copy() for name in names}

    sim.to_onnx_qdq()

    for name in names:
        assert np.array_equal(initializers[name].const_value.numpy(), before[name]), (
            name
        )
        assert np.array_equal(products[name].value.const_value.numpy(), before[name]), (
            name
        )

    sim.export(tmp_dir, "float_model")
    exported = onnx.load(os.path.join(tmp_dir, "float_model.onnx"))
    exported_params = {
        init.name: onnx.numpy_helper.to_array(init, base_dir=tmp_dir)
        for init in exported.graph.initializer
    }
    for name in names:
        assert np.array_equal(exported_params[name], before[name]), name


def test_set_param_value_is_seen_by_connected_graph():
    """
    Given: A sim
    When: A weight is written with set_param_value
    Then: The connected graph's product for that weight reads the new value
    """
    model = single_residual_model().model
    sim = QuantizationSimModel(copy.deepcopy(model), providers=CPU_PROVIDERS)
    conv = next(op for op in sim.connected_graph.ordered_ops if op.type == "Conv")
    weight = next(
        product
        for product, param_type in conv.parameters.values()
        if param_type == "weight"
    )
    current = sim.ir_model.graph.initializers[weight.name].const_value.numpy()
    new_value = np.full_like(current, 0.5)

    sim.set_param_value(weight.name, new_value)

    assert np.array_equal(weight.tensor.numpy(), new_value)
    assert (
        weight.value.const_value
        is sim.ir_model.graph.initializers[weight.name].const_value
    )
