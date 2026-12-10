# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

"""expert_predicates_on_cpu on a real, calibrated aimet-onnx sim of predicated experts.

The sim is built the way ``LLM_ONNX.instantiate_quantsim`` builds one, calibrated
with every expert forced, as the recipe chain does, and folded, as run_genai
does before evaluation. The claims under test: the right nodes move, nothing
else about the graph changes, the outputs are bit-identical, and leaving the
context restores the graph.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
onnx = pytest.importorskip("onnx")
pytest.importorskip("aimet_onnx")
modeling_qwen3_moe = pytest.importorskip(
    "transformers.models.qwen3_moe.modeling_qwen3_moe"
)

import torch.nn as nn  # noqa: E402
from transformers.models.qwen3_moe.configuration_qwen3_moe import (  # noqa: E402
    Qwen3MoeConfig,
)

from GenAILab.qai_hub_lm.transforms import exportable_moe  # noqa: E402
from GenAILab.qai_hub_lm.transforms.exportable_moe import (  # noqa: E402
    PredicatedExperts,
    _forced_onnx_sim,
    expert_predicates_on_cpu,
)

E, TOPK, HIDDEN, INTER, LAYERS = 8, 2, 32, 16, 2
CPU = ["CPUExecutionProvider"]
CUDA = ["CUDAExecutionProvider", "CPUExecutionProvider"]


class _MoELayer(nn.Module):
    """Router, top-k and predicated experts, with a residual: one MoE block."""

    def __init__(self, seed):
        super().__init__()
        torch.manual_seed(seed)
        config = Qwen3MoeConfig(
            hidden_size=HIDDEN, num_experts=E, moe_intermediate_size=INTER
        )
        fused = modeling_qwen3_moe.Qwen3MoeExperts(config)
        with torch.no_grad():
            fused.gate_up_proj.normal_(0, 0.1)
            fused.down_proj.normal_(0, 0.1)
        self.router = nn.Linear(HIDDEN, E, bias=False)
        self.experts = PredicatedExperts(fused, execution="predicated")

    def forward(self, x):
        # Routing in float32, as the real routers do (ONNX TopK takes no bf16)
        probs = self.router(x).float().softmax(-1)
        weights, index = probs.topk(TOPK, dim=-1)
        weights = weights / weights.sum(-1, keepdim=True)
        return x + self.experts(x, index, weights)


class _InBfloat16(nn.Module):
    """A bf16 model with float32 inputs and outputs: numpy has no bf16."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner.to(torch.bfloat16)

    def forward(self, x):
        return self.inner(x.to(torch.bfloat16)).float()


def _calibrated_sim(tmp_path, providers=CPU, dtype=torch.float32):
    from aimet_onnx import quantsim
    from aimet_onnx.quantsim import QuantizationSimModel
    from aimet_onnx.utils import duplicate_shared_initializers

    from GenAILab.qai_hub_lm.backends import QUANTSIM_CONFIG
    from GenAILab.qai_hub_lm.backends.onnx.export_utils import _dynamo_export
    from GenAILab.qai_hub_lm.backends.onnx.quantsim_utils import (
        AttributePatch,
        _disable_float_quantizers,
    )

    model = nn.Sequential(*(_MoELayer(seed) for seed in range(LAYERS))).eval()
    if dtype == torch.bfloat16:
        model = _InBfloat16(model)
    path = str(tmp_path / "moe.onnx")
    with torch.no_grad():
        _dynamo_export(
            model,
            (torch.randn(4, HIDDEN),),
            path,
            input_names=["x"],
            output_names=["y"],
            opset_version=22,
            dynamic_shapes=({0: torch.export.Dim("tokens", min=1, max=512)},),
        )
    # What LLM_ONNX.instantiate_quantsim does before and while building the sim
    model = onnx.load(path)
    duplicate_shared_initializers(model.graph)
    with (
        AttributePatch(quantsim, "op_types_to_tie_qtzrs", ["Concat"]),
        AttributePatch(quantsim, "_quantize_subgraphs", True),
        AttributePatch(
            quantsim,
            "op_outputs_to_ignore",
            quantsim.op_outputs_to_ignore + ["Slice", "Constant"],
        ),
    ):
        sim = QuantizationSimModel(
            model=model,
            quant_scheme="min_max",
            param_type="int8",
            activation_type="int16",
            config_file=QUANTSIM_CONFIG,
            providers=providers,
        )
    _disable_float_quantizers(sim)
    rng = np.random.default_rng(0)
    calibration = [
        {"x": rng.standard_normal((16, HIDDEN)).astype(np.float32)} for _ in range(4)
    ]
    with _forced_onnx_sim(sim, True):
        sim.compute_encodings(calibration)
    sim.fold_param_quantizers()
    return sim


_needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.fixture(
    scope="module",
    params=[
        pytest.param(CPU, id="cpu"),
        pytest.param(CUDA, id="cuda", marks=[pytest.mark.cuda, _needs_cuda]),
    ],
)
def sim(request, tmp_path_factory):
    return _calibrated_sim(tmp_path_factory.mktemp("moe"), request.param)


def _run(sim, x):
    return sim.session.run(None, {"x": x})[0]


def _inputs(tokens):
    x = np.random.default_rng(tokens).standard_normal((tokens, HIDDEN))
    return x.astype(np.float32)


def _tagged(sim):
    return [
        node
        for node in sim.model.model.graph.node
        if any(m.key == "layer_ann" for m in node.metadata_props)
    ]


def _producers(sim):
    return {o: node for node in sim.model.model.graph.node for o in node.output}


def _without_tags(graph):
    copy = onnx.GraphProto()
    copy.CopyFrom(graph)
    exportable_moe._restore_expert_predicates(copy)
    return copy.SerializeToString()


class TestWhatMoves:
    def test_every_experts_condition_chain(self, sim):
        """One chain per expert per layer, each ending in its If's condition."""
        import collections

        ifs = [n for n in sim.model.model.graph.node if n.op_type == "If"]
        assert len(ifs) == E * LAYERS
        with expert_predicates_on_cpu(sim) as moved:
            tagged = _tagged(sim)
            assert sorted(moved) == sorted(n.name for n in tagged)
            names = {n.name for n in tagged}
            producer = _producers(sim)
            assert all(producer[node.input[0]].name in names for node in ifs)
            by_op = collections.Counter(n.op_type for n in tagged)
            for op in ("Slice", "Abs", "Sign", "Max", "ReduceMax"):
                assert by_op[op] == E * LAYERS, op
            assert set(by_op) <= exportable_moe._PREDICATE_OPS

    def test_shared_routing_tensor_and_its_quantizer_stay(self, sim):
        """The routing weights feed every expert's math: they stay where they are."""
        with expert_predicates_on_cpu(sim):
            tagged = _tagged(sim)
            names = {n.name for n in tagged}
            producer = _producers(sim)
            slices = [n for n in tagged if n.op_type == "Slice"]
            routing = {s.input[0] for s in slices}
            assert len(routing) == LAYERS
            for name in routing:
                quantizer = producer[name]
                assert quantizer.op_type == "QcQuantizeOp"
                assert sim.qc_quantize_op_dict[quantizer.input[0]].enabled
                assert quantizer.name not in names
                assert producer[quantizer.input[0]].name not in names

    def test_enabled_quantizers_moved_are_on_the_mask(self, sim):
        """What the exactness argument rests on: the quantizers that move and
        are enabled quantize Abs, Sign and Max, the 0/1 mask's chain."""
        import collections

        with expert_predicates_on_cpu(sim):
            producer = _producers(sim)
            quantized = collections.Counter(
                producer[n.input[0]].op_type
                for n in _tagged(sim)
                if n.op_type == "QcQuantizeOp"
                and sim.qc_quantize_op_dict[n.input[0]].enabled
            )
        assert quantized == {op: E * LAYERS for op in ("Abs", "Sign", "Max")}

    def test_force_all_quantizers_that_move_are_disabled(self, sim):
        """Each expert reads its own copy of force_all (the sim unshares
        initializers), so its quantizer moves with the chain: a disabled one."""
        with expert_predicates_on_cpu(sim):
            names = {n.name for n in _tagged(sim)}
            graph = sim.model.model.graph
            force_all = {i.name for i in graph.initializer if "force_all" in i.name}
            readers = [n for n in graph.node if set(n.input) & force_all]
            assert {n.op_type for n in readers} == {"QcQuantizeOp"}
            moved = [n for n in readers if n.name in names]
            assert moved
            assert not any(sim.qc_quantize_op_dict[n.input[0]].enabled for n in moved)

    def test_only_metadata_changes(self, sim):
        """Nodes, edges and attributes are as they were; the tag is all that's added."""
        graph = sim.model.model.graph
        before = graph.SerializeToString()
        with expert_predicates_on_cpu(sim):
            assert graph.SerializeToString() != before
            assert _without_tags(graph) == before
            assert all(
                [(m.key, m.value) for m in n.metadata_props if m.key == "layer_ann"]
                == [("layer_ann", exportable_moe._PREDICATE_TAG)]
                for n in _tagged(sim)
            )

    def test_session_assigns_the_tag_to_the_cpu(self, sim):
        with expert_predicates_on_cpu(sim):
            value = sim._ort_session_options.get_session_config_entry(
                "session.layer_assignment_settings"
            )
            assert f"CPU(={exportable_moe._PREDICATE_TAG})" in value

    @pytest.mark.cuda
    @_needs_cuda
    def test_chains_run_on_the_cpu_ep(self, tmp_path):
        """ORT honours the assignment: Abs/Sign/Max of each chain on CPU, the
        routing quantizer and the experts' math on CUDA."""
        sim = _calibrated_sim(tmp_path, CUDA)
        sim._ort_session_options.add_session_config_entry(
            "session.record_ep_graph_assignment_info", "1"
        )
        sim._rebuild_session()

        def placement():
            return {
                node.name: subgraph.ep_name
                for subgraph in sim.session.get_provider_graph_assignment_info()
                for node in subgraph.get_nodes()
            }

        with expert_predicates_on_cpu(sim):
            inside = placement()
            tagged = _tagged(sim)
            routing = {
                _producers(sim)[n.input[0]].name for n in tagged if n.op_type == "Slice"
            }
        after = placement()
        core = [n.name for n in tagged if n.op_type in ("Abs", "Sign", "Max")]
        assert len(core) == 3 * E * LAYERS
        assert {inside[name] for name in core} == {"CPUExecutionProvider"}
        assert {inside[name] for name in routing} == {"CUDAExecutionProvider"}
        assert {after[name] for name in core} == {"CUDAExecutionProvider"}


class TestOutputs:
    @pytest.mark.parametrize("tokens", [1, 3, 64, 200])
    def test_bit_identical(self, sim, tokens):
        x = _inputs(tokens)
        expected = _run(sim, x)
        with expert_predicates_on_cpu(sim) as moved:
            assert moved
            got = _run(sim, x)
        np.testing.assert_array_equal(got, expected)


class TestRestore:
    def test_restores_graph_and_outputs(self, sim):
        graph = sim.model.model.graph
        before = graph.SerializeToString()
        x = _inputs(9)
        expected = _run(sim, x)
        with expert_predicates_on_cpu(sim):
            pass
        assert graph.SerializeToString() == before
        assert not _tagged(sim)
        np.testing.assert_array_equal(_run(sim, x), expected)

    def test_restores_after_an_exception(self, sim):
        before = sim.model.model.graph.SerializeToString()
        with pytest.raises(KeyError):
            with expert_predicates_on_cpu(sim):
                raise KeyError("inside")
        assert sim.model.model.graph.SerializeToString() == before

    def test_falls_back_when_the_session_rejects_the_assignment(self, sim, monkeypatch):
        """
        Given: A sim whose first session rebuild fails
        When: The predicates are moved
        Then: It warns, restores the graph, rebuilds the session and moves nothing
        """
        before = sim.model.model.graph.SerializeToString()
        x = _inputs(6)
        expected = _run(sim, x)
        rebuild = sim._rebuild_session
        calls = []

        def reject_first():
            calls.append(bool(_tagged(sim)))
            if len(calls) == 1:
                raise RuntimeError("ORT rejected the assignment")
            rebuild()

        monkeypatch.setattr(sim, "_rebuild_session", reject_first)
        with pytest.warns(UserWarning):
            with expert_predicates_on_cpu(sim) as moved:
                assert moved == []
                assert sim.model.model.graph.SerializeToString() == before
                np.testing.assert_array_equal(_run(sim, x), expected)
        assert calls == [True, False]
        assert sim.model.model.graph.SerializeToString() == before

    def test_nested_is_a_no_op(self, sim):
        with expert_predicates_on_cpu(sim) as outer:
            tagged = _tagged(sim)
            with expert_predicates_on_cpu(sim) as inner:
                assert inner == []
            assert _tagged(sim) == tagged
        assert outer and not _tagged(sim)

    def test_leftover_assignment_is_inert(self, sim):
        """ORT cannot drop a config entry; with no tagged node it matches nothing."""
        x = _inputs(5)
        with expert_predicates_on_cpu(sim):
            pass
        assert f"CPU(={exportable_moe._PREDICATE_TAG})" in (
            sim._ort_session_options.get_session_config_entry(
                "session.layer_assignment_settings"
            )
        )
        expected = _run(sim, x)
        with expert_predicates_on_cpu(sim):
            np.testing.assert_array_equal(_run(sim, x), expected)
        np.testing.assert_array_equal(_run(sim, x), expected)


def _bf16_chain_graph():
    """An expert predicate chain as a bf16 export lowers it, by hand."""
    from onnx import TensorProto, helper

    bf16, fp32 = TensorProto.BFLOAT16, TensorProto.FLOAT
    out = helper.make_tensor_value_info("o", fp32, None)
    branch = helper.make_graph(
        [helper.make_node("Identity", ["h"], ["o"])], "b", [], [out]
    )
    ints = TensorProto.INT64
    nodes = [
        helper.make_node("Slice", ["w", "s", "e", "a"], ["w0"], name="slice"),
        helper.make_node("Cast", ["w0"], ["w0f"], to=fp32, name="cast0"),
        helper.make_node("Abs", ["w0f"], ["abs"], name="abs"),
        helper.make_node("Cast", ["abs"], ["absb"], to=bf16, name="cast1"),
        helper.make_node("Sign", ["absb"], ["sign"], name="sign"),
        helper.make_node("Max", ["sign", "force_all"], ["mask"], name="max"),
        helper.make_node("Reshape", ["mask", "flat"], ["flat_mask"], name="reshape"),
        helper.make_node("Cast", ["flat_mask"], ["mf"], to=fp32, name="cast2"),
        helper.make_node("ReduceMax", ["mf", "a0"], ["r"], keepdims=0, name="rmax"),
        helper.make_node("Cast", ["r"], ["rb"], to=bf16, name="cast3"),
        helper.make_node("Cast", ["rb"], ["c"], to=TensorProto.BOOL, name="cast4"),
        helper.make_node("If", ["c"], ["y"], then_branch=branch, else_branch=branch),
    ]
    graph = helper.make_graph(
        nodes,
        "g",
        [
            helper.make_tensor_value_info("w", bf16, [4, 2]),
            helper.make_tensor_value_info("h", fp32, [4]),
        ],
        [helper.make_tensor_value_info("y", fp32, None)],
        initializer=[
            helper.make_tensor("force_all", bf16, [1], [0]),
            helper.make_tensor("s", ints, [1], [0]),
            helper.make_tensor("e", ints, [1], [1]),
            helper.make_tensor("a", ints, [1], [1]),
            helper.make_tensor("flat", ints, [1], [-1]),
            helper.make_tensor("a0", ints, [1], [0]),
        ],
        value_info=[helper.make_tensor_value_info("sign", bf16, None)],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 22)])
    model.ir_version = 10  # what ORT 1.32 loads
    return model


class _FakeSim:
    """What expert_predicates_on_cpu reads of a sim; counts session rebuilds and invalidations."""

    def __init__(self, model):
        import onnxruntime as ort

        self.model = type("ONNXModel", (), {"model": model})()
        self.session = object()
        self.rebuilds = 0
        self.invalidations = 0
        self._ort_session_options = ort.SessionOptions()

    def _rebuild_session(self):
        self.rebuilds += 1

    def _invalidate_session(self):
        self.invalidations += 1


class TestBfloat16:
    """The CPU EP has no bf16 Max: it is computed in float32 between Casts."""

    def test_max_computed_in_float_between_casts(self):
        from onnx import TensorProto

        sim = _FakeSim(_bf16_chain_graph())
        graph = sim.model.model.graph
        with expert_predicates_on_cpu(sim) as moved:
            assert "max" in moved
            nodes = {n.name: n for n in graph.node}
            producer = {o: n for n in graph.node for o in n.output}
            (maximum,) = [n for n in graph.node if n.op_type == "Max"]
            assert [producer[name].op_type for name in maximum.input] == ["Cast"] * 2
            assert [producer[name].input[0] for name in maximum.input] == [
                "sign",
                "force_all",
            ]
            (after,) = [n for n in graph.node if maximum.output[0] in n.input]
            assert after.op_type == "Cast" and after.output[0] == "mask"
            for cast in (*(producer[name] for name in maximum.input), after):
                assert cast.name not in moved
                assert [(m.key, m.value) for m in cast.metadata_props] == [
                    ("layer_ann", exportable_moe._PREDICATE_TAG)
                ]
                (to,) = [a.i for a in cast.attribute if a.name == "to"]
                assert to == (
                    TensorProto.BFLOAT16 if cast is after else TensorProto.FLOAT
                )
            # Abs and ReduceMax already compute in float32: left as they are
            assert nodes["abs"].input[0] == "w0f" and nodes["rmax"].input[0] == "mf"
            # Still topologically sorted
            seen = {i.name for i in graph.input} | {i.name for i in graph.initializer}
            for node in graph.node:
                assert all(name in seen for name in node.input), node.name
                seen.update(node.output)

    def test_every_moved_node_has_a_cpu_kernel(self):
        """The patched graph runs on the CPU EP; the original cannot (bf16 Max)."""
        import onnxruntime as ort

        model = _bf16_chain_graph()
        with pytest.raises(Exception, match="Max"):
            ort.InferenceSession(model.SerializeToString(), providers=CPU)
        sim = _FakeSim(model)
        with expert_predicates_on_cpu(sim):
            ort.InferenceSession(model.SerializeToString(), providers=CPU)

    def test_restored_byte_for_byte(self):
        sim = _FakeSim(_bf16_chain_graph())
        before = sim.model.model.SerializeToString()
        with pytest.raises(KeyError):
            with expert_predicates_on_cpu(sim):
                assert sim.model.model.SerializeToString() != before
                raise KeyError("inside")
        assert sim.model.model.SerializeToString() == before
        # Built on entry, to fall back if ORT rejects it; on exit only dropped
        assert (sim.rebuilds, sim.invalidations) == (1, 1)

    def test_graph_nodes_stay_the_same_objects(self):
        """The sim caches NodeProto references: they must still be the graph's."""
        sim = _FakeSim(_bf16_chain_graph())
        graph = sim.model.model.graph
        maximum = next(n for n in graph.node if n.op_type == "Max")
        with expert_predicates_on_cpu(sim):
            maximum.doc_string = "inside"
        assert next(n for n in graph.node if n.op_type == "Max").doc_string == "inside"


@pytest.fixture(scope="module")
def bf16_sim(tmp_path_factory):
    return _calibrated_sim(
        tmp_path_factory.mktemp("moe_bf16"), CUDA, dtype=torch.bfloat16
    )


@pytest.mark.cuda
@_needs_cuda
class TestBfloat16Sim:
    """A calibrated bf16 sim on CUDA, the configuration MoE models are run in."""

    @pytest.mark.parametrize("tokens", [1, 3, 64, 200])
    def test_bit_identical(self, bf16_sim, tokens):
        x = _inputs(tokens)
        expected = _run(bf16_sim, x)
        with expert_predicates_on_cpu(bf16_sim) as moved:
            graph = bf16_sim.model.model.graph
            maxima = [n for n in graph.node if n.op_type == "Max" and n.name in moved]
            assert len(maxima) == E * LAYERS
            got = _run(bf16_sim, x)
        np.testing.assert_array_equal(got, expected)

    def test_chains_run_on_the_cpu_ep(self, tmp_path):
        """The Max and its float32 Casts included, by ORT's own account."""
        sim = _calibrated_sim(tmp_path, CUDA, dtype=torch.bfloat16)
        sim._ort_session_options.add_session_config_entry(
            "session.record_ep_graph_assignment_info", "1"
        )
        with expert_predicates_on_cpu(sim) as moved:
            where = {
                node.name: subgraph.ep_name
                for subgraph in sim.session.get_provider_graph_assignment_info()
                for node in subgraph.get_nodes()
            }
            graph = sim.model.model.graph
            ops = {n.name: n.op_type for n in graph.node}
            casts = [n.name for n in _tagged(sim) if n.name not in moved]
        core = [n for n in moved if ops[n] in ("Abs", "Sign", "Max")]
        assert len(core) == 3 * E * LAYERS
        assert len(casts) == 3 * E * LAYERS  # two in, one out per Max
        assert {where[name] for name in (*core, *casts)} == {"CPUExecutionProvider"}

    def test_restores_graph(self, bf16_sim):
        before = bf16_sim.model.model.graph.SerializeToString()
        with expert_predicates_on_cpu(bf16_sim):
            assert bf16_sim.model.model.graph.SerializeToString() != before
        assert bf16_sim.model.model.graph.SerializeToString() == before


class TestSessionAssignment:
    def test_existing_assignment_is_extended(self):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.add_session_config_entry(
            "session.layer_assignment_settings", "gpu:0(=other)"
        )
        exportable_moe._assign_tag_to_cpu(options)
        exportable_moe._assign_tag_to_cpu(options)
        assert options.get_session_config_entry(
            "session.layer_assignment_settings"
        ) == (f"gpu:0(=other); CPU(={exportable_moe._PREDICATE_TAG})")


class TestNoOp:
    def test_torch_module(self):
        with expert_predicates_on_cpu(nn.Linear(2, 2)) as moved:
            assert moved == []

    def test_sim_without_experts(self):
        from GenAILab.tests.unit.onnx.test_generator_utils import _tiny_sim

        sim = _tiny_sim()
        before = sim.model.model.graph.SerializeToString()
        session = sim.session
        with expert_predicates_on_cpu(sim) as moved:
            assert moved == []
            assert sim.session is session
        assert sim.session is session
        assert sim.model.model.graph.SerializeToString() == before

    def test_if_without_force_all_is_not_an_expert(self):
        """An If whose condition chain does not read force_all is someone else's."""
        from onnx import TensorProto, helper

        float_out = helper.make_tensor_value_info("o", TensorProto.FLOAT, None)
        branch = helper.make_graph(
            [helper.make_node("Identity", ["x"], ["o"])], "b", [], [float_out]
        )
        graph = helper.make_graph(
            [
                helper.make_node("Abs", ["x"], ["a"], name="abs"),
                helper.make_node("Sign", ["a"], ["s"], name="sign"),
                helper.make_node("Max", ["s", "one"], ["m"], name="max"),
                helper.make_node("ReduceMax", ["m"], ["r"], keepdims=0, name="rmax"),
                helper.make_node("Cast", ["r"], ["c"], to=TensorProto.BOOL, name="c"),
                helper.make_node(
                    "If", ["c"], ["y"], then_branch=branch, else_branch=branch
                ),
            ],
            "g",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [4])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
            initializer=[helper.make_tensor("one", TensorProto.FLOAT, [1], [1.0])],
        )

        sim = _FakeSim(helper.make_model(graph))
        with expert_predicates_on_cpu(sim) as moved:
            assert moved == []
        assert (sim.rebuilds, sim.invalidations) == (0, 0)
        assert not any(n.metadata_props for n in sim.model.model.graph.node)
