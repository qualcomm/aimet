# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

import itertools
import operator
from functools import lru_cache
import numpy as np
import yaml
import torch
from torch.export import ExportedProgram
from torch.export.graph_signature import InputSpec
import pytest
from aimet_torch.nn.modules import custom
from aimet_torch.experimental.backends import OpSchema, BackendDescription
from aimet_torch.experimental.export._utils import (
    _is_torch_ao_q_node,
    _is_torch_ao_dq_node,
    _is_torch_ao_qdq_node,
    _eval_node,
)
import aimet_torch.quantization as Q
from aimet_torch.experimental.export.exported_program import AIMETExportedProgram
from aimet_torch.experimental.backends.schema import BackendDescription, qtype


def _assert_graph_fully_quantized(
    ep: ExportedProgram,
    w8a16_op_schemas: dict[str, OpSchema],
):
    quantizable_nodes = [
        node
        for node in ep.graph.nodes
        if node.op != "placeholder"
        and node.op != "output"
        and node.target != operator.getitem
        and not _is_torch_ao_qdq_node(node)
    ]
    assert quantizable_nodes, "No quantizable nodes found in the graph"

    for node in quantizable_nodes:
        assert node.target.name() in w8a16_op_schemas
        expected_schema = w8a16_op_schemas[node.target.name()]
        _assert_op_schema(node, expected_schema)


def _assert_op_schema(node: torch.fx.Node, expected_schema: OpSchema):
    for input_node, arg_spec in zip(node.args, expected_schema.signature.inputs):
        if not arg_spec.qtype:
            continue

        if node.target == torch.ops.aten.cat.default:
            assert isinstance(input_node, (list, tuple))
            input_nodes = input_node
            assert all(isinstance(n, torch.fx.Node) for n in input_nodes)
        else:
            assert isinstance(input_node, torch.fx.Node)
            input_nodes = [input_node]

        for input_node in input_nodes:
            *_, qtype = input_node.args
            expected_qtype = getattr(torch, arg_spec.qtype.dtype)
            assert qtype == expected_qtype

            if arg_spec.qtype.channel_axis is None:
                assert input_node.target.overloadpacket in (
                    torch.ops.quantized_decomposed.quantize_per_tensor,
                    torch.ops.quantized_decomposed.dequantize_per_tensor,
                )
            else:
                assert input_node.target.overloadpacket in (
                    torch.ops.quantized_decomposed.quantize_per_channel,
                    torch.ops.quantized_decomposed.dequantize_per_channel,
                )
                _, _, _, channel_axis, *_ = input_node.args
                assert channel_axis == arg_spec.qtype.channel_axis

    if isinstance(node.meta["val"], (tuple, list)):
        # Node returns a list of tensors.
        # In this case, `node` will be followed by getitem nodes for each output tensor as below
        #
        #                              +-------> getitem --------> y0
        #   x -> node -> (y0, y1, y2) -+-------> getitem --------> y1
        #                              +-------> getitem --------> y2
        #                                  (`all_output_nodes`)
        all_output_nodes = list(node.users)
    else:
        all_output_nodes = [node]

    for output_node, ret_spec in zip(
        all_output_nodes, expected_schema.signature.outputs
    ):
        if not ret_spec.qtype:
            continue
        assert isinstance(output_node, torch.fx.Node)

        (q,) = output_node.users
        assert _is_torch_ao_q_node(q)
        *_, qtype = q.args
        expected_qtype = getattr(torch, ret_spec.qtype.dtype)
        assert qtype == expected_qtype

        if ret_spec.qtype.channel_axis is None:
            assert q.target.overloadpacket in (
                torch.ops.quantized_decomposed.quantize_per_tensor,
                torch.ops.quantized_decomposed.dequantize_per_tensor,
            )
        else:
            assert q.target.overloadpacket in (
                torch.ops.quantized_decomposed.quantize_per_channel,
                torch.ops.quantized_decomposed.dequantize_per_channel,
            )
            _, _, _, channel_axis, *_ = q.args
            assert channel_axis == ret_spec.qtype.channel_axis


def _get_min_max_range(node: torch.fx.Node) -> tuple[float, float]:
    if not _is_torch_ao_qdq_node(node):
        raise ValueError(f"Node {node.name} is not a quantize/dequantize node")

    _, scale, zero_point, qmin, qmax, *_ = node.args
    min = (qmin - zero_point) * scale
    max = (qmax - zero_point) * scale
    return min, max


@pytest.fixture
def module(request):
    cls = request.param

    match cls:
        case torch.nn.Conv1d | torch.nn.Conv2d | torch.nn.Conv3d:
            return cls(3, 3, 3).eval()
        case (
            torch.nn.ConvTranspose1d
            | torch.nn.ConvTranspose2d
            | torch.nn.ConvTranspose3d
        ):
            return cls(3, 3, 3).eval()
        case torch.nn.Linear:
            return cls(10, 10).eval()
        case torch.nn.ReLU | torch.nn.PReLU:
            return cls().eval()
        case torch.nn.Softmax | torch.nn.LogSoftmax | torch.nn.Sigmoid:
            return cls().eval()
        case (
            custom.Asin
            | custom.Atan
            | custom.Sin
            | custom.Cos
            | torch.nn.Tanh
            | custom.Concat
        ):
            return cls().eval()
        case custom.MatMul:
            return cls().eval()
        case custom.Mean:
            return cls().eval()
        case torch.nn.Sequential:
            return torch.nn.Sequential(
                torch.nn.Conv2d(3, 3, 3),
                torch.nn.ReLU(),
                torch.nn.Softmax(),
                custom.Mean(),
            ).eval()
        case torch.nn.LayerNorm:
            return cls(10).eval()
        case torch.nn.InstanceNorm2d:
            return cls(num_features=3, affine=True).eval()
        case torch.nn.BatchNorm2d:
            return torch.nn.BatchNorm2d(
                num_features=3,
                eps=1e-5,
                momentum=0.1,
                affine=True,
                track_running_stats=True,
            ).eval()
        case torch.nn.RMSNorm:
            return cls(normalized_shape=10, eps=1e-8, elementwise_affine=True).eval()
        case custom.Permute | custom.Pad | custom.Equal | custom.Where:
            return cls().eval()
        case torch.nn.Embedding:
            return cls(20, 8).eval()
        case _:
            raise NotImplementedError


@pytest.fixture
def example_inputs(module):
    match module:
        case torch.nn.Conv1d() | torch.nn.ConvTranspose1d():
            return (torch.randn(1, 3, 10),)
        case torch.nn.Conv3d() | torch.nn.ConvTranspose3d():
            return (torch.randn(1, 3, 10, 10, 10),)
        case torch.nn.Linear():
            return (torch.randn(1, 3, 10),)
        case custom.MatMul() | custom.Concat():
            return (torch.randn(10, 10), torch.randn(10, 10))
        case custom.Permute():
            return (torch.randn(1, 3, 10, 10), (0, 2, 3, 1))
        case torch.nn.Embedding():
            return (torch.randint(0, 20, (1, 10)),)
        case custom.Equal():
            return (torch.randn(10, 10), torch.randn(10, 10))
        case custom.Where():
            return (
                torch.rand(10, 10) > 0.5,
                torch.randn(10, 10),
                torch.randn(10, 10),
            )
        case custom.Pad():
            return (torch.randn(1, 3, 10, 10), (1, 1, 1, 1))
        case custom.Asin():
            return (torch.tensor([-1.0, 0.0, 1.0]),)
        case _:
            return (torch.randn(1, 3, 10, 10),)


@pytest.fixture(scope="session")
def w8a16_op_schemas():
    htp_v73 = BackendDescription.from_backend_id("htp_v73")
    return {
        f"{domain}::{op_type}": schema
        for (domain, op_type), schemas in htp_v73.all_ops.items()
        for schema in schemas
        if schema.signature.tag in ("w8a16", "a16", "a16xa8")
    }


@pytest.mark.parametrize(
    "module",
    [
        custom.Asin,
        custom.Concat,
        custom.Cos,
        custom.Sin,
        custom.Equal,
        custom.MatMul,
        custom.Mean,
        custom.Pad,
        custom.Permute,
        custom.Where,
        torch.nn.BatchNorm2d,
        torch.nn.Conv1d,
        torch.nn.Conv2d,
        torch.nn.Conv3d,
        torch.nn.ConvTranspose1d,
        torch.nn.ConvTranspose2d,
        torch.nn.ConvTranspose3d,
        torch.nn.Embedding,
        torch.nn.InstanceNorm2d,
        torch.nn.LayerNorm,
        torch.nn.Linear,
        torch.nn.LogSoftmax,
        torch.nn.PReLU,
        torch.nn.ReLU,
        torch.nn.RMSNorm,
        torch.nn.Sequential,
        torch.nn.Sigmoid,
        torch.nn.Softmax,
        torch.nn.Tanh,
    ],
    indirect=True,
)
def test_fully_quantized(tmp_path, module, example_inputs, w8a16_op_schemas):
    """
    Given: nn.Module included in quantization IR
    When: compute missing encodings with target backend specified
    Then: All nodes in the graph should be quantized with the correct dtype
    """
    ep = torch.export.export(module, example_inputs)
    ep = AIMETExportedProgram.from_exported_program(ep)
    ep.configure(
        qtzn_profile={"*": ["w8a16", "a16", "a16xa8"]},
        target_backends="htp_v73",
    )

    with ep.compute_encodings():
        outputs = ep.module()(*example_inputs)

        if isinstance(outputs, torch.Tensor):
            outputs = (outputs,)

        for output in outputs:
            assert not output.isnan().any()

    ep.finalize()

    # Make sure ExportedProgram object can be saved and loaded correctly
    torch.export.save(ep, tmp_path / "ep.pt2")
    ep = torch.export.load(tmp_path / "ep.pt2")
    _assert_graph_fully_quantized(ep, w8a16_op_schemas)

    if isinstance(
        module,
        (
            torch.nn.Conv1d,
            torch.nn.Conv2d,
            torch.nn.Conv3d,
            torch.nn.ConvTranspose1d,
            torch.nn.ConvTranspose2d,
            torch.nn.ConvTranspose3d,
            torch.nn.Linear,
        ),
    ):
        """
        Int32 bias encoding of affine operators (conv/linear) should be
        analytically derived as bias_scale = input_scale * weight_scale,
        instead of being statistically calibrated from the bias values.
        """
        affine_ops = (
            torch.ops.aten.conv1d.default,
            torch.ops.aten.conv2d.default,
            torch.ops.aten.conv3d.default,
            torch.ops.aten.conv_transpose1d.default,
            torch.ops.aten.conv_transpose2d.input,
            torch.ops.aten.conv_transpose3d.input,
            torch.ops.aten.linear.default,
        )
        (affine_node,) = [n for n in ep.graph.nodes if n.target in affine_ops]
        input_dq, weight_dq, bias_dq = affine_node.args
        assert _is_torch_ao_dq_node(input_dq)
        assert _is_torch_ao_dq_node(weight_dq)
        assert _is_torch_ao_dq_node(bias_dq)

        input_scale = _eval_node(input_dq.args[1], ep)
        weight_scale = _eval_node(weight_dq.args[1], ep)
        bias_scale = _eval_node(bias_dq.args[1], ep)

        assert torch.allclose(bias_scale, input_scale * weight_scale)

    if isinstance(module, (torch.nn.Softmax, torch.nn.Sigmoid)):
        """
        Softmax/Sigmoid output should be set to [0, 1] range after quantization
        """
        (output_dq,) = ep.graph.output_node().all_input_nodes
        min, max = _get_min_max_range(output_dq)
        assert min == 0.0
        assert np.allclose(max, 1.0, rtol=1e-4)

    if isinstance(module, torch.nn.LogSoftmax):
        """
        LogSoftmax output should be set to [?, 0] range after quantization
        """
        (output_dq,) = ep.graph.output_node().all_input_nodes
        min, max = _get_min_max_range(output_dq)
        assert max == 0.0

    if isinstance(module, (custom.Sin, custom.Cos, torch.nn.Tanh)):
        """
        Sin/Cos/Tanh output should be set to [-1, 1] range after quantization
        """
        (output_dq,) = ep.graph.output_node().all_input_nodes
        min, max = _get_min_max_range(output_dq)
        assert np.allclose(min, -1.0, rtol=1e-4)
        assert np.allclose(max, 1.0, rtol=1e-4)

    if isinstance(module, torch.nn.ReLU):
        """
        Relu output should be set to [0, ?] range after quantization
        """
        (output_dq,) = ep.graph.output_node().all_input_nodes
        min, _ = _get_min_max_range(output_dq)
        assert min == 0.0

    if isinstance(module, (torch.nn.ReLU, custom.Mean, custom.Permute)):
        """
        Relu and ReduceMean's input range should be euqal to the output range
        """
        (input, *_) = ep.graph.find_nodes(op="placeholder")
        (input_q,) = input.users
        (output_dq,) = ep.graph.output_node().all_input_nodes
        input_range = _get_min_max_range(input_q)
        output_range = _get_min_max_range(output_dq)
        assert input_range == output_range

    if isinstance(module, custom.Concat):
        """
        Concat's input range should be equal to the output range
        """
        (output_dq,) = ep.graph.output_node().all_input_nodes
        output_range = _get_min_max_range(output_dq)
        for input in ep.graph.find_nodes(op="placeholder"):
            (input_q,) = input.users
            input_range = _get_min_max_range(input_q)
            assert input_range == output_range

    if isinstance(module, (custom.Asin, custom.Atan)):
        """
        Asin/Atan's output range should be [-π/2, π/2]
        """
        (output_dq,) = ep.graph.output_node().all_input_nodes
        out_min, out_max = _get_min_max_range(output_dq)
        assert np.isclose(out_min, -np.pi / 2, atol=0.001)
        assert np.isclose(out_max, np.pi / 2, atol=0.001)

    if isinstance(module, custom.Asin):
        """
        Asin's input range should be [-0.99, 0.99] to avoid NaN output
        """
        (input, *_) = ep.graph.find_nodes(op="placeholder")
        (input_q,) = input.users
        in_min, in_max = _get_min_max_range(input_q)
        assert np.isclose(in_min, -0.99, atol=0.001)
        assert np.isclose(in_max, 0.99, atol=0.001)


def test_wildcard_overwrite():
    yaml_config = yaml.safe_load("""
name: test
ops:
  - op_type: "*"
    type_constraints:
      a8: {"*": "uint8"}
  - op_type: "aten::relu"
    type_constraints:
      a16: {"*": "uint16"}
""")
    bd = BackendDescription.from_yaml(yaml_config)

    for (domain, op_type), schemas in bd.all_ops.items():
        expected_qtype = (
            qtype("uint16") if (domain, op_type) == ("aten", "relu") else qtype("uint8")
        )
        assert all(
            arg_spec.qtype in (None, expected_qtype)
            for schema in schemas
            for arg_spec in itertools.chain(
                schema.signature.inputs, schema.signature.outputs
            )
        )

        if (domain, op_type) == ("aten", "_assert_scalar"):
            # aten::_assert_scaalar only has non-quantizable input/outputs
            continue

        # To prevent trivial test passing
        assert any(
            arg_spec.qtype == expected_qtype
            for schema in schemas
            for arg_spec in itertools.chain(
                schema.signature.inputs, schema.signature.outputs
            )
        ), op_type


class _InputQuantizedConv(torch.nn.Module):
    """Conv2d whose input is already quantized, but whose output is not."""

    def __init__(self, out_scale: float):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 3, 3)
        self.out_scale = out_scale

    def forward(self, x):
        out = self.conv(x)
        out = torch.ops.quantized_decomposed.quantize_per_tensor(
            out, self.out_scale, 0, 0, 255, torch.uint8
        )
        out = torch.ops.quantized_decomposed.dequantize_per_tensor(
            out, self.out_scale, 0, 0, 255, torch.uint8
        )
        return out


def test_skip_already_quantized_input():
    """
    Given: Conv2d whose output is already quantized with a pre-existing encoding
    When: compute missing encodings with target backend specified
    Then: The pre-existing output encoding should be preserved without redundant QDQ,
          while the unquantized input, weight and bias should still be quantized
    """
    expected_out_scale = 0.1
    module = _InputQuantizedConv(expected_out_scale).eval()
    example_inputs = (torch.randn(1, 3, 10, 10),)

    ep = torch.export.export(module, example_inputs)
    ep = AIMETExportedProgram.from_exported_program(ep).configure("w8a16", "htp_v73")

    with ep.compute_encodings():
        ep.module()(*example_inputs)

    ep.finalize()

    (conv,) = [n for n in ep.graph.nodes if n.target == torch.ops.aten.conv2d.default]

    inp, weight, bias = conv.args
    assert _is_torch_ao_dq_node(inp)
    assert _is_torch_ao_dq_node(weight)
    assert _is_torch_ao_dq_node(bias)

    (output_q,) = conv.users
    assert _is_torch_ao_q_node(output_q)
    _, output_scale, *_ = output_q.args
    assert output_scale == expected_out_scale


def test_htp_v69_w8a16_layernorm_fallback(subtests):
    """
    When: Configure layernorm with htp_v69 + w4a16, w8a16, or w16a16 profile
    Then: Layernorm should fallback to w8a16 kernel,
          since htp_v69 does not support w16a16 layernorm
    """
    module = torch.nn.LayerNorm(10).eval()
    example_inputs = (torch.randn(1, 3, 10),)

    ep_orig = torch.export.export(module, example_inputs)

    for i, profile in enumerate(["w4a16", "w8a16", "w16a16"]):
        with subtests.test(msg=profile, i=i):
            ep = AIMETExportedProgram.from_exported_program(ep_orig).configure(
                qtzn_profile=profile,
                target_backends="htp_v69",
            )

            with ep.compute_encodings():
                ep.module()(*example_inputs)

            ep.finalize()

            (layernorm,) = [
                n
                for n in ep.graph.nodes
                if n.target == torch.ops.aten.native_layer_norm.default
            ]

            inp_dq, _, weight_dq, *_ = layernorm.args
            assert _is_torch_ao_dq_node(inp_dq)
            assert _is_torch_ao_dq_node(weight_dq)

            *_, inp_dtype = inp_dq.args
            assert inp_dtype == torch.uint16

            *_, weight_dtype = weight_dq.args
            assert weight_dtype == torch.uint8

            (getitem,) = layernorm.users
            (output_q,) = getitem.users
            *_, output_dtype = output_q.args
            assert output_dtype == torch.uint16
