# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

"""``exportable_mamba2_chunk_scan`` must match HF's torch reference SSD scan."""

import collections

import pytest
import torch

modeling_nemotron_h = pytest.importorskip(
    "transformers.models.nemotron_h.modeling_nemotron_h"
)

from GenAILab.qai_hub_lm.transforms.exportable_mamba2 import (  # noqa: E402
    exportable_mamba2_chunk_scan,
)

CHUNK = 16
HEADS, HEAD_DIM, GROUPS, STATE = 4, 8, 2, 8
TOL = 1e-4


def _inputs(batch, seq, *, seed=0, groups=GROUPS):
    """Random ``(x, dt, A, B, C, D, initial state)`` in the reference's layout."""
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(batch, seq, HEADS, HEAD_DIM, generator=gen)
    dt = torch.nn.functional.softplus(torch.randn(batch, seq, HEADS, generator=gen))
    A = -torch.randn(HEADS, generator=gen).exp()
    B = torch.randn(batch, seq, groups, STATE, generator=gen)
    C = torch.randn(batch, seq, groups, STATE, generator=gen)
    D = torch.randn(HEADS, generator=gen)
    state = torch.randn(batch, HEADS, HEAD_DIM, STATE, generator=gen)
    return x, dt, A, B, C, D, state


def _reference(x, dt, A, B, C, D, state):
    return modeling_nemotron_h.mamba2_chunk_scan(
        x,
        dt,
        A,
        B,
        C,
        chunk_size=min(x.shape[1], CHUNK),
        D=D,
        initial_states=state,
        return_final_states=True,
    )


def _assert_close(actual, expected):
    for a, e in zip(actual, expected):
        assert a.shape == e.shape
        torch.testing.assert_close(a, e, atol=TOL, rtol=TOL)


@pytest.mark.parametrize(
    "seq",
    [CHUNK, 3 * CHUNK + 5, CHUNK // 2 + 1, 1],
    ids=["one_chunk", "chunks_plus_tail", "shorter_than_a_chunk", "decode"],
)
def test_matches_reference(seq):
    inputs = _inputs(2, seq)
    _assert_close(
        exportable_mamba2_chunk_scan(*inputs[:5], CHUNK, *inputs[5:]),
        _reference(*inputs),
    )


@pytest.mark.parametrize("groups", [1, HEADS], ids=["one_group", "group_per_head"])
def test_group_to_head_expansion_matches_reference(groups):
    """Each head reads its own group's B and C, at either extreme of sharing."""
    inputs = _inputs(2, CHUNK + 3, groups=groups)
    _assert_close(
        exportable_mamba2_chunk_scan(*inputs[:5], CHUNK, *inputs[5:]),
        _reference(*inputs),
    )


def test_defaults_match_no_skip_and_zero_state():
    x, dt, A, B, C, _, state = _inputs(1, 2 * CHUNK)
    _assert_close(
        exportable_mamba2_chunk_scan(x, dt, A, B, C, CHUNK),
        _reference(x, dt, A, B, C, None, torch.zeros_like(state)),
    )


def test_decode_continues_prefill():
    """Prefill then one decode step equals scanning all tokens at once."""
    x, dt, A, B, C, D, state = _inputs(1, 2 * CHUNK + 1, seed=1)
    _, prefill_state = exportable_mamba2_chunk_scan(
        x[:, :-1], dt[:, :-1], A, B[:, :-1], C[:, :-1], CHUNK, D, state
    )
    step = exportable_mamba2_chunk_scan(
        x[:, -1:], dt[:, -1:], A, B[:, -1:], C[:, -1:], CHUNK, D, prefill_state
    )
    full, full_state = _reference(x, dt, A, B, C, D, state)
    _assert_close(step, (full[:, -1:], full_state))


def test_zero_dt_positions_are_inert():
    """Left pads with ``dt == 0`` leave real outputs and the state as if absent,
    with a different pad count per row, the first filling a whole chunk."""
    seq, real_lengths = 2 * CHUNK, [CHUNK - 3, 2 * CHUNK - 1]
    x, dt, A, B, C, D, state = _inputs(len(real_lengths), seq, seed=2)
    for row, length in enumerate(real_lengths):
        dt[row, : seq - length] = 0
    out, final_state = exportable_mamba2_chunk_scan(x, dt, A, B, C, CHUNK, D, state)
    for row, length in enumerate(real_lengths):
        real = slice(seq - length, None)
        rows = slice(row, row + 1)
        expected = _reference(
            x[rows, real],
            dt[rows, real],
            A,
            B[rows, real],
            C[rows, real],
            D,
            state[rows],
        )
        _assert_close((out[rows, real], final_state[rows]), expected)


def _sequential_float64(x, dt, A, B, C, D, state):
    """The SSM recurrence one token at a time in float64: the exact result,
    which the reference, computing in fp32 whatever its inputs, is not."""
    x, dt, A, B, C, D, state = (t.double() for t in (x, dt, A, B, C, D, state))
    B, C = (t.repeat_interleave(HEADS // t.shape[2], dim=2) for t in (B, C))
    outputs = []
    for t in range(x.shape[1]):
        decay = (dt[:, t] * A).exp()[..., None, None]
        x_dt = x[:, t] * dt[:, t, :, None]
        state = state * decay + x_dt[..., None] * B[:, t, :, None, :]
        outputs.append((state @ C[:, t, ..., None]).squeeze(-1) + D[:, None] * x[:, t])
    return torch.stack(outputs, dim=1).float(), state.float()


@pytest.mark.parametrize(
    "large_steps",
    [slice(None, None, CHUNK), slice(0, 1)],
    ids=["every_chunk", "first_chunk_only"],
)
def test_fast_decay_matches_exact_recurrence(large_steps):
    """On NemotronH's fastest heads one step's log-decay reaches about -1.6e6.
    A span that starts after such a step and covers only small ones sits on
    cumulative sums near -1e6, where fp32 steps by 0.06: subtracting two of
    them misses the span's decay by several percent, which summing it directly
    does not. A large step in every chunk exercises the spans within a chunk;
    one only in the first leaves the decays across later chunks nonzero, which
    exercises the spans across chunks."""
    x, dt, A, B, C, D, state = _inputs(1, 3 * CHUNK + 5, seed=4)
    A = torch.full_like(A, -1e6)
    dt = dt * 1e-7
    dt[:, large_steps] = 1.0
    inputs = (x, dt, A, B, C, D, state)
    _assert_close(
        exportable_mamba2_chunk_scan(*inputs[:5], CHUNK, *inputs[5:]),
        _sequential_float64(*inputs),
    )


def test_wide_rate_spread_matches_exact_recurrence():
    """NemotronH's heads decay at rates from 1e-5 to 3e5 within one layer:
    taken through the log and bounded at -MAX_DECAY, the slowest heads keep
    their rates and the fastest still forget at once."""
    x, dt, _, B, C, D, state = _inputs(1, 3 * CHUNK + 5, seed=5)
    A = -torch.tensor([1e-5, 1e-2, 1e2, 3e5])
    inputs = (x, dt, A, B, C, D, state)
    _assert_close(
        exportable_mamba2_chunk_scan(*inputs[:5], CHUNK, *inputs[5:]),
        _sequential_float64(*inputs),
    )


def test_traces_with_jit():
    """aimet-torch's quantsim builds its connected graph with torch.jit.trace."""

    class _Wrapper(torch.nn.Module):
        def forward(self, *inputs):
            return exportable_mamba2_chunk_scan(*inputs[:5], CHUNK, *inputs[5:])

    inputs = _inputs(1, 2 * CHUNK + 3)
    traced = torch.jit.trace(_Wrapper(), inputs)
    _assert_close(traced(*inputs), _reference(*inputs))


class TestOnnxExport:
    """The rule must export to one graph that serves every sequence length."""

    class _Wrapper(torch.nn.Module):
        def forward(self, x, dt, A, B, C, D, state):
            return exportable_mamba2_chunk_scan(x, dt, A, B, C, CHUNK, D, state)

    @staticmethod
    def _export(tmp_path):
        """Export with a dynamic seq dim, the way the backend declares it."""
        onnx = pytest.importorskip("onnx")
        seq_axis = {1: torch.export.Dim.AUTO}
        path = str(tmp_path / "mamba2.onnx")
        torch.onnx.export(
            TestOnnxExport._Wrapper().eval(),
            _inputs(1, 2 * CHUNK),
            path,
            dynamo=True,
            dynamic_shapes=(seq_axis, seq_axis, None, seq_axis, seq_axis, None, None),
            opset_version=18,
        )
        return onnx.load(path), path

    def test_inter_chunk_recurrence_is_one_scan(self, tmp_path):
        """One Scan, which AI Hub unrolls at a fixed length; no Loop, which it
        rejects, no branch on the symbolic length, which would specialize the
        graph, and the decays are MatMuls, not CumSum or Trilu."""
        model, _ = self._export(tmp_path)
        op_types = collections.Counter(n.op_type for n in model.graph.node)
        assert op_types["Scan"] == 1, op_types
        assert not set(op_types) & {"Loop", "If", "CumSum", "Trilu"}, op_types

    def test_no_tensor_exceeds_rank_4(self, tmp_path):
        """The HTP backend rejects rank-5 ops when building the context binary."""
        onnx = pytest.importorskip("onnx")
        model, _ = self._export(tmp_path)
        inferred = onnx.shape_inference.infer_shapes(model)
        ranks = {
            v.name: len(v.type.tensor_type.shape.dim)
            for v in (*inferred.graph.value_info, *inferred.graph.output)
            if v.type.tensor_type.HasField("shape")
        }
        assert max(ranks.values()) <= 4, {n: r for n, r in ranks.items() if r > 4}

    def test_padding_stays_in_the_graph(self, tmp_path):
        """Without Pad the exporter has specialized the seq axis to whole chunks;
        see ``test_exportable_linear_attention`` for the failure mode."""
        model, _ = self._export(tmp_path)
        assert "Pad" in [n.op_type for n in model.graph.node]

    def test_decay_rate_enters_only_as_its_log(self, tmp_path):
        """A per-tensor int16 grid over ``A`` (1e-5 to 3e5) zeroes its slow
        heads' rates, so ``A`` reaches the graph only as ``log(-A)``."""
        model, _ = self._export(tmp_path)
        a_input = model.graph.input[2].name
        consumers = collections.defaultdict(list)
        for n in model.graph.node:
            for i in n.input:
                consumers[i].append(n)
        # Every path from A reaches a Log before any arithmetic on A itself
        reached, frontier = [], [a_input]
        while frontier:
            for n in consumers[frontier.pop()]:
                reached.append(n.op_type)
                if n.op_type != "Log":
                    frontier.extend(n.output)
        assert "Log" in reached and not {"Mul", "Add"} & set(reached), reached

    def test_graph_size_is_sequence_length_independent(self, tmp_path):
        """Guards against the chunks silently unrolling into the graph."""
        model, _ = self._export(tmp_path)
        # A generous bound that catches an unroll, not op-count drift: 129 today,
        # with 7 more in the Scan body
        assert len(model.graph.node) < 200, len(model.graph.node)

    def test_one_graph_serves_every_sequence_length(self, tmp_path):
        """Decode, a ragged length and several chunks all run on one graph, and
        a short length still runs after a long one."""
        ort = pytest.importorskip("onnxruntime")
        _, path = self._export(tmp_path)
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        names = [i.name for i in sess.get_inputs()]
        for seq in (1, CHUNK + 1, 3 * CHUNK, 32 * CHUNK + 3, 1):
            inputs = _inputs(1, seq, seed=3)
            outputs = sess.run(None, dict(zip(names, (t.numpy() for t in inputs))))
            _assert_close([torch.from_numpy(o) for o in outputs], _reference(*inputs))


def test_registered_as_required_for_export():
    from GenAILab.bench.yaml_config_parser import YAMLConfigParser
    from GenAILab.qai_hub_lm.transforms.exportable_mamba2 import register_adaptations

    # tests/unit/conftest.py wipes the registry before each test
    register_adaptations()
    assert YAMLConfigParser.get_required_export_adaptations("nemotron_h") == [
        "ExportableMamba2"
    ]
