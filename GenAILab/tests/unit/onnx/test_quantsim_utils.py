# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for ONNX quantsim utility functions."""

from unittest.mock import MagicMock

import pytest
import torch

from aimet_onnx.common.defs import float16, float32, int4
from aimet_onnx.defs import QSpec
from GenAILab.bench.precision import Granularity, WeightPrecision


class TestWeightPrecisionToQSpec:
    @pytest.mark.parametrize(
        "precision, expected",
        [
            (WeightPrecision(qtype=float16), QSpec.per_tensor(float16)),
            (WeightPrecision(qtype=float32), QSpec.per_tensor(float32)),
            (
                WeightPrecision(qtype=int4, granularity=Granularity.PCQ),
                QSpec.per_channel(int4),
            ),
            (
                WeightPrecision(
                    qtype=int4,
                    granularity=Granularity.BQ,
                    block_size=64,
                ),
                QSpec.blockwise(int4, block_size=64, symmetric=True),
            ),
            (
                WeightPrecision(
                    qtype=int4,
                    granularity=Granularity.LPBQ,
                    block_size=32,
                ),
                QSpec.lpbq(int4, block_size=32),
            ),
        ],
    )
    def test_conversion(self, precision, expected):
        from GenAILab.qai_hub_lm.backends.onnx.quantsim_utils import (
            weight_precision_to_qspec,
        )

        assert weight_precision_to_qspec(precision) == expected


class TestDisableFloatQuantizers:
    @pytest.mark.parametrize("precision", ["float16", "float32"])
    def test_disables_float_quantizers(self, precision):
        from aimet_onnx.defs import qtype
        from GenAILab.qai_hub_lm.backends.onnx.quantsim_utils import (
            _disable_float_quantizers,
        )

        quantizer = MagicMock()
        quantizer.precision.return_value = qtype.from_string(precision)
        sim = MagicMock()
        sim.qc_quantize_op_dict = {"tensor": quantizer}

        _disable_float_quantizers(sim)

        assert quantizer.enabled is False

    def test_leaves_integer_quantizers_enabled(self):
        from aimet_onnx.common.defs import int8
        from GenAILab.qai_hub_lm.backends.onnx.quantsim_utils import (
            _disable_float_quantizers,
        )

        quantizer = MagicMock()
        quantizer.precision.return_value = int8
        quantizer.enabled = True
        sim = MagicMock()
        sim.qc_quantize_op_dict = {"tensor": quantizer}

        _disable_float_quantizers(sim)

        assert quantizer.enabled is True


def _rope_sim():
    """A real sim over a RoPE-like graph: int position_ids -> Cast -> Mul(inv_freq),
    plus a float inv_freq that position_ids only shapes (Shape -> Expand -> Cast)."""
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    from aimet_onnx.quantsim import QuantizationSimModel

    inv_freq = numpy_helper.from_array(
        np.array([1.0, 0.1, 0.01, 0.001], dtype=np.float32), "inv_freq"
    )
    nodes = [
        helper.make_node("Cast", ["position_ids"], ["pos_f"], "pos_cast", to=1),
        helper.make_node("Mul", ["pos_f", "inv_freq"], ["freqs"], "mul"),
        helper.make_node("Cos", ["freqs"], ["cos"], "cos"),
        helper.make_node("Shape", ["position_ids"], ["pos_shape"], "shape"),
        helper.make_node("Expand", ["inv_freq", "pos_shape"], ["inv_exp"], "expand"),
        helper.make_node("Cast", ["inv_exp"], ["inv_exp_f"], "float_cast", to=1),
    ]
    graph = helper.make_graph(
        nodes,
        "rope",
        [helper.make_tensor_value_info("position_ids", TensorProto.INT64, [1, 4])],
        [
            helper.make_tensor_value_info("cos", TensorProto.FLOAT, [1, 4]),
            helper.make_tensor_value_info("inv_exp_f", TensorProto.FLOAT, [1, 4]),
        ],
        initializer=[inv_freq],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8
    )
    sim = QuantizationSimModel(
        onnx.shape_inference.infer_shapes(model),
        dummy_input={"position_ids": np.arange(4, dtype=np.int64)[None]},
        providers=["CPUExecutionProvider"],
    )
    # aimet-onnx >= 2.44 enables int -> float Cast output quantizers on its own;
    # enable everything so the test does not depend on the installed version.
    for quantizer in sim.qc_quantize_op_dict.values():
        quantizer.enabled = True
    return sim


class TestDisablePositionCastQuantizers:
    def test_disables_only_the_position_cast_output(self):
        from GenAILab.qai_hub_lm.backends.onnx.quantsim_utils import (
            _disable_position_cast_quantizers,
        )

        sim = _rope_sim()

        assert _disable_position_cast_quantizers(sim) == ["pos_f"]
        assert not sim.qc_quantize_op_dict["pos_f"].enabled
        # Downstream RoPE activations stay quantized, as does the float Cast that
        # position_ids only shapes.
        assert sim.qc_quantize_op_dict["freqs"].enabled
        assert sim.qc_quantize_op_dict["inv_exp_f"].enabled

    def test_graph_without_position_ids_is_untouched(self):
        from GenAILab.qai_hub_lm.backends.onnx.quantsim_utils import (
            _disable_position_cast_quantizers,
        )

        sim = _rope_sim()

        assert _disable_position_cast_quantizers(sim, "missing") == []
        assert all(q.enabled for q in sim.qc_quantize_op_dict.values())


_TORCH_ALLOCATOR_HOOKS = {
    "gpu_external_alloc": "1",
    "gpu_external_free": "2",
    "gpu_external_empty_cache": "3",
}


@pytest.fixture
def ort_allocator(monkeypatch):
    """ort_allocator with CUDA device 0 current"""
    from GenAILab.qai_hub_lm.backends.onnx import ort_allocator

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    return ort_allocator


def _fail_to_build():
    raise RuntimeError("Ninja is required to load C++ extensions")


class TestGetOrtProviders:
    @pytest.fixture(autouse=True)
    def _choose_allocator_afresh(self):
        # The allocator is chosen once per process; each test sets its own env var
        from GenAILab.qai_hub_lm.backends.onnx.ort_allocator import (
            use_torch_cuda_allocator,
        )

        use_torch_cuda_allocator.cache_clear()
        yield
        use_torch_cuda_allocator.cache_clear()

    def test_cpu_device(self):
        from GenAILab.qai_hub_lm.backends.onnx.quantsim_utils import get_ort_providers

        providers = get_ort_providers(torch.device("cpu"))
        assert providers == ["CPUExecutionProvider"]

    def test_cuda_device_with_index(self, monkeypatch):
        from GenAILab.qai_hub_lm.backends.onnx.quantsim_utils import get_ort_providers

        monkeypatch.setenv("GENAILAB_ORT_CUDA_ALLOCATOR", "ort")
        providers = get_ort_providers(torch.device("cuda", 0))
        assert len(providers) == 2
        assert providers[0] == ("CUDAExecutionProvider", {"device_id": 0})
        assert providers[1] == "CPUExecutionProvider"

    def test_cuda_device_without_index(self, monkeypatch):
        from GenAILab.qai_hub_lm.backends.onnx.quantsim_utils import get_ort_providers

        monkeypatch.setenv("GENAILAB_ORT_CUDA_ALLOCATOR", "ort")
        providers = get_ort_providers(torch.device("cuda"))
        assert providers == ["CUDAExecutionProvider", "CPUExecutionProvider"]

    @pytest.mark.parametrize("value", [None, "torch"])
    def test_torch_allocator_by_default_or_env_var(
        self, ort_allocator, monkeypatch, value
    ):
        from GenAILab.qai_hub_lm.backends.onnx.quantsim_utils import get_ort_providers

        if value is None:
            monkeypatch.delenv("GENAILAB_ORT_CUDA_ALLOCATOR", raising=False)
        else:
            monkeypatch.setenv("GENAILAB_ORT_CUDA_ALLOCATOR", value)
        monkeypatch.setattr(
            ort_allocator, "_torch_allocator_addresses", lambda: _TORCH_ALLOCATOR_HOOKS
        )

        providers = get_ort_providers(torch.device("cuda", 0))
        assert providers == [
            (
                "CUDAExecutionProvider",
                {
                    "device_id": 0,
                    "use_ep_level_unified_stream": "1",
                    **_TORCH_ALLOCATOR_HOOKS,
                },
            ),
            "CPUExecutionProvider",
        ]
        # The CPU EP never sees the torch allocator.
        assert get_ort_providers(torch.device("cpu")) == ["CPUExecutionProvider"]

    def test_default_falls_back_to_ort_arena_if_hooks_cannot_build(
        self, ort_allocator, monkeypatch
    ):
        from GenAILab.qai_hub_lm.backends.onnx.quantsim_utils import get_ort_providers

        monkeypatch.delenv("GENAILAB_ORT_CUDA_ALLOCATOR", raising=False)
        monkeypatch.setattr(ort_allocator, "_torch_allocator_addresses", _fail_to_build)

        providers = get_ort_providers(torch.device("cuda", 0))
        assert providers == [
            ("CUDAExecutionProvider", {"device_id": 0}),
            "CPUExecutionProvider",
        ]
        assert not ort_allocator.use_torch_cuda_allocator()

    def test_default_falls_back_to_ort_arena_without_cuda(
        self, ort_allocator, monkeypatch
    ):
        monkeypatch.delenv("GENAILAB_ORT_CUDA_ALLOCATOR", raising=False)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        monkeypatch.setattr(ort_allocator, "_torch_allocator_addresses", _fail_to_build)

        assert not ort_allocator.use_torch_cuda_allocator()

    def test_torch_env_var_raises_if_hooks_cannot_build(
        self, ort_allocator, monkeypatch
    ):
        from GenAILab.qai_hub_lm.backends.onnx.quantsim_utils import get_ort_providers

        monkeypatch.setenv("GENAILAB_ORT_CUDA_ALLOCATOR", "torch")
        monkeypatch.setattr(ort_allocator, "_torch_allocator_addresses", _fail_to_build)

        with pytest.raises(RuntimeError, match="Ninja"):
            get_ort_providers(torch.device("cuda", 0))

    def test_torch_allocator_rejects_non_current_device(
        self, ort_allocator, monkeypatch
    ):
        from GenAILab.qai_hub_lm.backends.onnx.quantsim_utils import get_ort_providers

        monkeypatch.setenv("GENAILAB_ORT_CUDA_ALLOCATOR", "torch")
        monkeypatch.setattr(ort_allocator, "_torch_allocator_addresses", lambda: {})

        with pytest.raises(ValueError, match="current CUDA device"):
            get_ort_providers(torch.device("cuda", 1))

    def test_allocator_env_var_rejects_unknown_value(self, monkeypatch):
        from GenAILab.qai_hub_lm.backends.onnx.quantsim_utils import get_ort_providers

        monkeypatch.setenv("GENAILAB_ORT_CUDA_ALLOCATOR", "bfc")
        with pytest.raises(ValueError, match="GENAILAB_ORT_CUDA_ALLOCATOR"):
            get_ort_providers(torch.device("cuda", 0))


class TestQuantizeEmbeddingWeights:
    def test_bfloat16_matches_float32(self):
        from GenAILab.qai_hub_lm.backends.onnx.quantsim_utils import (
            quantize_embedding_weights,
        )

        # An asymmetric range (as in real embeddings) gives a nonzero offset,
        # which bfloat16 arithmetic cannot add and subtract back exactly.
        torch.manual_seed(0)
        weight = (torch.randn(1024, 64) * 0.05).clamp(-0.3, 0.2).to(torch.bfloat16)
        fp32_emb = torch.nn.Embedding.from_pretrained(weight.float())
        bf16_emb = torch.nn.Embedding.from_pretrained(weight.clone())

        quantize_embedding_weights(fp32_emb, 16)
        quantize_embedding_weights(bf16_emb, 16)

        assert bf16_emb.weight.dtype == torch.bfloat16
        torch.testing.assert_close(bf16_emb.weight, fp32_emb.weight.to(torch.bfloat16))


class TestAttributePatch:
    def test_sets_and_restores_attribute(self):
        from GenAILab.qai_hub_lm.backends.onnx.quantsim_utils import AttributePatch

        class Obj:
            x = 10

        obj = Obj()
        with AttributePatch(obj, "x", 42):
            assert obj.x == 42
        assert obj.x == 10

    def test_creates_and_removes_new_attribute(self):
        from GenAILab.qai_hub_lm.backends.onnx.quantsim_utils import AttributePatch

        class Obj:
            pass

        obj = Obj()
        assert not hasattr(obj, "y")
        with AttributePatch(obj, "y", 99):
            assert obj.y == 99
        assert not hasattr(obj, "y")

    def test_restores_class_level_attribute(self):
        from GenAILab.qai_hub_lm.backends.onnx.quantsim_utils import AttributePatch

        class Obj:
            z = "original"

        obj = Obj()
        with AttributePatch(obj, "z", "patched"):
            assert obj.z == "patched"
        # After exit, the instance override is removed, class attr remains
        assert obj.z == "original"


class TestRemoveActivationQuantizers:
    def test_disables_activation_quantizers(self):
        from GenAILab.qai_hub_lm.backends.onnx.quantsim_utils import (
            _remove_activation_quantizers,
        )

        mock_qsim = MagicMock()
        act_op = MagicMock()
        weight_op = MagicMock()
        mock_qsim.qc_quantize_op_dict = {
            "act_tensor": act_op,
            "weight_tensor": weight_op,
        }
        mock_qsim.activation_names = {"act_tensor"}

        _remove_activation_quantizers(mock_qsim)

        act_op.reset_encoding_stats.assert_called_once()
        assert act_op.enabled is False
        weight_op.reset_encoding_stats.assert_not_called()


def _quantizer_nodes(sim):
    """Every QcQuantizeOp node, control-flow bodies included, by the tensor it quantizes."""
    from aimet_onnx.common.onnx._utils import _iterate_graphs_recursive

    return {
        node.input[0]: node
        for graph in _iterate_graphs_recursive(sim.model.model.graph)
        for node in graph.node
        if node.op_type == "QcQuantizeOp"
    }


def _graph_outputs(sim):
    from aimet_onnx.common.onnx._utils import _iterate_graphs_recursive

    return {
        output.name
        for graph in _iterate_graphs_recursive(sim.model.model.graph)
        for output in graph.output
    }


def _if_sim():
    """A calibrated sim of an If with quantized tensors inside both branches.

    x -> Relu -> h;  then: h -> Relu -> t1 -> Mul(t1, t1) -> t_o;  else: h -> Neg -> e1 -> Abs -> e_o
    """
    import aimet_onnx.quantsim as quantsim
    import numpy as np
    import onnx
    from onnx import TensorProto, helper

    from GenAILab.qai_hub_lm.backends.onnx.quantsim_utils import AttributePatch

    def info(name, elem=TensorProto.FLOAT, shape=(4, 4)):
        return helper.make_tensor_value_info(name, elem, list(shape))

    then_branch = helper.make_graph(
        [
            helper.make_node("Relu", ["h"], ["t1"], name="t_relu"),
            helper.make_node("Mul", ["t1", "t1"], ["t_o"], name="t_mul"),
        ],
        "then",
        [],
        [info("t_o")],
    )
    else_branch = helper.make_graph(
        [
            helper.make_node("Neg", ["h"], ["e1"], name="e_neg"),
            helper.make_node("Abs", ["e1"], ["e_o"], name="e_abs"),
        ],
        "else",
        [],
        [info("e_o")],
    )
    graph = helper.make_graph(
        [
            helper.make_node("Relu", ["x"], ["h"], name="pre"),
            helper.make_node(
                "If",
                ["cond"],
                ["y"],
                name="the_if",
                then_branch=then_branch,
                else_branch=else_branch,
            ),
        ],
        "outer",
        [info("x"), info("cond", TensorProto.BOOL, (1,))],
        [info("y")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    with AttributePatch(quantsim, "_quantize_subgraphs", True):
        sim = quantsim.QuantizationSimModel(model, providers=["CPUExecutionProvider"])
    x = np.random.default_rng(0).standard_normal((4, 4)).astype(np.float32)
    sim.compute_encodings([{"x": x, "cond": np.array([c])} for c in (True, False)])
    return sim, x


class TestRemoveDisabledQuantizers:
    def test_removes_disabled_nodes_and_keeps_outputs(self):
        """
        Given: a calibrated sim with a disabled activation quantizer
        When: _remove_disabled_quantizers() is called
        Then: 1) the disabled quantizer's node is gone, the enabled ones' remain
              2) the quantizer object stays in qc_quantize_op_dict, still disabled
              3) the output is bit-identical
        """
        import numpy as np

        from GenAILab.qai_hub_lm.backends.onnx.quantsim_utils import (
            _remove_disabled_quantizers,
        )
        from GenAILab.tests.unit.onnx.test_generator_utils import _tiny_sim

        sim = _tiny_sim()
        x = {"x": np.random.randn(1, 8).astype(np.float32)}
        sim.compute_encodings([x])
        sim.qc_quantize_op_dict["x"].enabled = False
        enabled = {
            name
            for name in _quantizer_nodes(sim)
            if sim.qc_quantize_op_dict[name].enabled
        }
        expected = sim.session.run(None, x)[0]

        _remove_disabled_quantizers(sim)

        assert "x" not in _quantizer_nodes(sim)
        assert enabled <= set(_quantizer_nodes(sim))
        assert sim.qc_quantize_op_dict["x"].enabled is False
        np.testing.assert_array_equal(sim.session.run(None, x)[0], expected)

    def test_graph_output_quantizer_keeps_its_node(self):
        """A disabled quantizer on a graph output keeps its node, so the output name is unchanged."""
        import numpy as np

        from GenAILab.qai_hub_lm.backends.onnx.quantsim_utils import (
            _remove_disabled_quantizers,
        )
        from GenAILab.tests.unit.onnx.test_generator_utils import _tiny_sim

        sim = _tiny_sim()
        x = {"x": np.random.randn(1, 8).astype(np.float32)}
        sim.compute_encodings([x])
        outputs = [o.name for o in sim.session.get_outputs()]
        (quantized,) = [
            name
            for name, node in _quantizer_nodes(sim).items()
            if node.output[0] in outputs
        ]
        sim.qc_quantize_op_dict[quantized].enabled = False
        expected = sim.session.run(None, x)[0]

        _remove_disabled_quantizers(sim)

        assert quantized in _quantizer_nodes(sim)
        assert [o.name for o in sim.session.get_outputs()] == outputs
        np.testing.assert_array_equal(sim.session.run(None, x)[0], expected)

    def test_nothing_to_remove_leaves_the_sim_alone(self, monkeypatch):
        """With no removable quantizer, the graph is untouched and the session not rebuilt."""
        from GenAILab.qai_hub_lm.backends.onnx.quantsim_utils import (
            _remove_disabled_quantizers,
        )
        from GenAILab.tests.unit.onnx.test_generator_utils import _tiny_sim

        sim = _tiny_sim()
        for quantizer in sim.qc_quantize_op_dict.values():
            quantizer.enabled = True
        before = sim.model.model.SerializeToString()
        rebuilds = []
        monkeypatch.setattr(sim, "_rebuild_session", lambda: rebuilds.append(1))

        _remove_disabled_quantizers(sim)

        assert sim.model.model.SerializeToString() == before
        assert not rebuilds

    @pytest.mark.parametrize("cond", [True, False])
    def test_quantizers_inside_if_branches(self, cond):
        """
        Given: an If whose branches hold quantizers, with every quantizer disabled
        When: _remove_disabled_quantizers() is called
        Then: only quantizers on graph outputs (top level or branch outputs) keep
              a node, and the output is bit-identical for either branch
        """
        import numpy as np

        from GenAILab.qai_hub_lm.backends.onnx.quantsim_utils import (
            _remove_disabled_quantizers,
        )

        sim, x = _if_sim()
        assert {"t1", "e1"} <= set(_quantizer_nodes(sim))
        for quantizer in sim.qc_quantize_op_dict.values():
            quantizer.enabled = False
        feed = {"x": x, "cond": np.array([cond])}
        expected = sim.session.run(None, feed)[0]

        _remove_disabled_quantizers(sim)

        nodes = _quantizer_nodes(sim)
        assert not {"h", "t1", "e1"} & set(nodes)
        assert all(node.output[0] in _graph_outputs(sim) for node in nodes.values())
        np.testing.assert_array_equal(sim.session.run(None, feed)[0], expected)
