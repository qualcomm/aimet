# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

"""Exportable Mamba2 SSD (state space duality) scan for NemotronH.

exportable_mamba2_chunk_scan computes what HF's torch reference
modeling_nemotron_h.mamba2_chunk_scan computes, written to export as one
graph that serves every sequence length, prefill and decode alike:

  - No tensor exceeds rank 4: batch and heads are merged into one axis.
  - Contractions are MatMuls rather than broadcast-multiply-and-sum einsums.
  - The decay matrix within a chunk is the reference's
    ``exp(segment_sum(...))`` as MatMuls (``_segment_decay``): no CumSum,
    Trilu or -inf fill.
  - The inter-chunk recurrence is a scan carrying the SSM state, which lowers
    to one ONNX Scan whose trip count is the chunk count. At a fixed length of
    one chunk, as AR-128 and AR-1 are, it runs once, so a deployment can
    replace it by its body, as QNN has no Scan.
  - The chunk extent is min(seq_len, chunk_size) via torch.sym_min and
    the sequence is padded unconditionally.

The adaptation also makes the attention layers attend per KV head group
(grouped_attention_forward). HF's eager_attention_forward repeats each KV head
across its query heads with repeat_kv, an Expand: HTP runs it in float, and
quantizing its output instead converts the whole repeated cache every step.
Here each KV head's query heads are stacked along the sequence axis and attend
to that KV head once, so the cache is read as is.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

# Private path: ``scan`` has no public alias as of torch 2.11
from torch._higher_order_ops.scan import scan

from transformers import PreTrainedModel
from transformers.models.nemotron_h import modeling_nemotron_h

from GenAILab.bench.yaml_config_parser import YAMLConfigParser


# The largest log-decay kept, of one step and of one chunk. Any bound whose
# decay is lost works: in fp32, exp(-20) ~ 2e-9 vanishes next to the undecayed
# terms it sums with, and an int16 decay on [0, 1] already rounds exp(-12) to
# 0. Simulated W4A16 PPL is flat over bounds of 10 to 100. A smaller bound
# gives the log-decays a finer int16 grid, and the sums within a chunk, which
# reach chunk_size * MAX_DECAY, one too.
MAX_DECAY = 20.0
# dt floor inside the log, for padded steps (dt == 0). Their log-decay is then
# -|A| * _MIN_DT, which must stay inert: below half the int16 grid step on
# [-MAX_DECAY, 0], about 1.5e-4, so _MIN_DT < 1.5e-4 / max|A|, about 5e-10 for
# NemotronH (max |A| ~ 2.7e5). 1e-13 leaves a log-decay of -2.7e-8. A smaller
# floor widens the Log output's range, log(1e-13) ~ -30, and coarsens its grid.
_MIN_DT = 1e-13


def _step_log_decay(dt: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
    """``dt * A`` per step, bounded at ``-MAX_DECAY``, computed in the log domain.

    NemotronH's ``A`` spans 1e-5 to 3e5 in magnitude across a layer's heads,
    and its log-decays reach -6e9: no int16 grid holds either, and quantized
    per tensor they zero most heads' rates. ``log(-A)`` (``A_log``, folded to
    a constant at export) spans about [-12, 13], the log-rate tensors here lie
    in about [-42, log(MAX_DECAY)], and the log-decay in [-MAX_DECAY, 0].
    Beyond the bound the decay is already lost next to the undecayed terms.

    This is the first ``Log`` in a GenAILab export. The QNN ONNX converter
    supports it (QAIRT 2.52), and a quantized ``dt`` of 0 (a pad) is clamped to
    ``_MIN_DT``, whose log-rate keeps the step inert.
    """
    log_rate = torch.log(-A) + torch.log(dt.clamp(min=_MIN_DT))
    return -log_rate.clamp(max=math.log(MAX_DECAY)).exp()


def _segment_decay(log_decay: torch.Tensor) -> torch.Tensor:
    """``exp(segment_sum(log_decay))`` from HF's reference, written to export.

    :param log_decay: ``(..., n, 1)`` per-step log-decays, along ``n``.
    :return: ``(..., n, n)`` decays, entry ``[t, s]`` the decay from step ``s``
        to step ``t``, ``exp(sum_{s < k <= t} a_k)``, and ``0`` for ``s > t``.

    """
    idx = torch.arange(log_decay.shape[-2], device=log_decay.device)
    upto = (idx[:, None] >= idx[None, :]).to(torch.float32)
    strict = (idx[:, None] > idx[None, :]).to(torch.float32)
    return (upto @ (log_decay * strict)).exp() * upto


def _per_head(
    per_group: torch.Tensor, per_head: torch.Tensor, heads_per_group: int
) -> torch.Tensor:
    """``per_group`` repeated to each of its group's heads, times ``per_head``.

    The repeat is a broadcast within one Mul: rows ``b*H + h`` are
    ``(b*G + g, j)`` for ``h = g * heads_per_group + j``, so no Expand runs.

    :param per_group: ``(BG, nc, l, X)``.
    :param per_head: ``(BH, nc, l, X)`` or ``(BH, nc, l, 1)``.
    :return: ``(BH, nc, l, X)``.
    """
    rows, num_chunks, length, width = per_group.shape
    product = per_group.reshape(rows, 1, -1, width) * per_head.reshape(
        rows, heads_per_group, -1, per_head.shape[-1]
    )
    return product.reshape(-1, num_chunks, length, width)


def exportable_mamba2_chunk_scan(
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int,
    D: torch.Tensor | None = None,
    initial_states: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mamba2 SSD scan; arguments as in ``mamba2_chunk_scan``, ``dt`` prepared.

    :param hidden_states: ``(batch, seq_len, heads, head_dim)`` input ``x``.
    :param dt: ``(batch, seq_len, heads)`` step sizes, already softplus'ed and
        clamped; ``0`` at padded positions.
    :param A: ``(heads,)`` negative state decay rates.
    :param B: ``(batch, seq_len, groups, state_size)`` input projection.
    :param C: ``(batch, seq_len, groups, state_size)`` output projection.
    :param chunk_size: Upper bound on the chunk extent, not a fixed width.
    :param D: Optional ``(heads,)`` skip connection.
    :param initial_states: Optional ``(batch, heads, head_dim, state_size)``.
    :return: ``(output (batch, seq_len, heads, head_dim), final state
        (batch, heads, head_dim, state_size))``, both in fp32.
    """
    batch_size, seq_len, num_heads, head_dim = hidden_states.shape
    num_groups, state_size = B.shape[2:]

    # Merge batch and heads: x (BH, S, P), dt and the log-decay (BH, S), and
    # batch and groups: B, C (BG, S, N), repeated to heads only in the Mul
    # that scales them (_per_head)
    x = hidden_states.float().transpose(1, 2).reshape(-1, seq_len, head_dim)
    dt = dt.float().transpose(1, 2).reshape(-1, seq_len)
    log_decay = _step_log_decay(dt, A.float().repeat(batch_size)[:, None])
    B, C = (t.float().transpose(1, 2).reshape(-1, seq_len, state_size) for t in (B, C))
    heads_per_group = num_heads // num_groups

    # sym_min keeps the extent symbolic under dynamo. It rejects the tensor
    # sizes torch.jit.trace (quantsim's connected graph) passes, which min takes
    if isinstance(seq_len, torch.SymInt):
        chunk_size = torch.sym_min(seq_len, chunk_size)
    else:
        chunk_size = min(seq_len, chunk_size)

    pad_size = (chunk_size - seq_len % chunk_size) % chunk_size
    # Padded tail positions have dt == 0 and so are inert, like masked ones
    x_dt = F.pad(x * dt[..., None], (0, 0, 0, pad_size))
    log_decay = F.pad(log_decay, (0, pad_size))
    B, C = (F.pad(t, (0, 0, 0, pad_size)) for t in (B, C))

    # Into chunks: (BH or BG, num_chunks, chunk, ...)
    x_dt, B, C = (
        t.reshape(t.shape[0], -1, chunk_size, t.shape[-1]) for t in (x_dt, B, C)
    )
    log_decay = log_decay.reshape(log_decay.shape[0], -1, chunk_size)

    # The log-decay over the steps of each chunk up to t, and after t. Each is
    # a sum over its own span, never a difference, as in ``_segment_decay``
    log_decay = log_decay.unsqueeze(-1)  # (BH, nc, l, 1)
    idx = torch.arange(chunk_size, device=x_dt.device)
    cum = ((idx[:, None] >= idx[None, :]).to(torch.float32) @ log_decay).squeeze(-1)
    rest = ((idx[:, None] < idx[None, :]).to(torch.float32) @ log_decay).squeeze(-1)

    # Intra-chunk: y_t = sum_{s <= t} C_t . B_s exp(sum_{s < k <= t} a_k) x_s dt_s,
    # C_t . B_s once per group
    y = (
        _per_head(C @ B.transpose(-1, -2), _segment_decay(log_decay), heads_per_group)
        @ x_dt
    )

    # Per chunk: C decayed from the chunk start, which reads the carried state,
    # B decayed to the chunk end, which writes it with x dt, and the chunk's
    # decay, bounded like each step's. The decay e scales B rather than x dt,
    # as x^T @ (B * e) == (x * e)^T @ B: on HTP, scaling x dt (last axis
    # P = 80) took ~10x the cycles of scaling C (last axis N = 128, as B's)
    C_from_start = _per_head(C, cum.exp().unsqueeze(-1), heads_per_group)
    B_to_end = _per_head(B, rest.exp().unsqueeze(-1), heads_per_group)
    chunk_decay = cum[..., -1:].clamp(min=-MAX_DECAY).exp().unsqueeze(-1)

    state = (
        torch.zeros(
            x.shape[0], head_dim, state_size, dtype=torch.float32, device=x.device
        )
        if initial_states is None
        else initial_states.float().reshape(-1, head_dim, state_size)
    )

    def _chunk_step(
        state: torch.Tensor, xs_i: list[torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        c_i, b_i, x_i, decay_i = xs_i
        # (state @ c_i^T)^T rather than c_i @ state^T: the transpose moves the
        # (l, P) output, not the (P, N) state, of which decode reads all
        y_i = (state @ c_i.transpose(-1, -2)).transpose(-1, -2)  # (BH, l, P)
        next_state = state * decay_i + x_i.transpose(-1, -2) @ b_i
        return next_state, y_i

    # ``scan`` iterates dim 0, so the chunk axis moves to the front
    xs = [t.movedim(1, 0) for t in (C_from_start, B_to_end, x_dt, chunk_decay)]
    if torch.compiler.is_compiling():
        state, y_off = scan(_chunk_step, state, xs)
    else:
        # Eager calls and torch.jit.trace (quantsim's connected graph) loop:
        # outside dynamo, ``scan`` compiles itself, which jit.trace rejects
        y_off = []
        for xs_i in zip(*xs):
            state, y_i = _chunk_step(state, list(xs_i))
            y_off.append(y_i)
        y_off = torch.stack(y_off)
    y = y + y_off.movedim(0, 1)

    y = y.reshape(y.shape[0], -1, head_dim)[:, :seq_len]
    if D is not None:
        y = y + D.float().repeat(batch_size)[:, None, None] * x
    y = y.reshape(batch_size, num_heads, seq_len, head_dim).transpose(1, 2)

    return y, state.reshape(batch_size, num_heads, head_dim, state_size)


def _patch_exportable_mamba2_mixers(model: PreTrainedModel) -> None:
    """Swap the Mamba2 mixers' SSD scan for the exportable one.

    Runs after ``_patch_mamba2_mixers``, which installs the padded forward
    that calls ``mamba2_chunk_scan``.
    """
    for module in model.modules():
        if isinstance(module, modeling_nemotron_h.NemotronHMamba2Mixer):
            # A stock mixer never reads the seam: setting it would leave HF's
            # scan in the export with no error
            if "mamba2_chunk_scan" not in vars(module):
                raise RuntimeError(
                    "ExportableMamba2 needs the padded Mamba2 forward; run "
                    "_patch_mamba2_mixers first."
                )
            module.mamba2_chunk_scan = exportable_mamba2_chunk_scan


def grouped_attention_forward(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``eager_attention_forward``, arguments and outputs alike, with the query
    heads grouped instead of the KV heads repeated.

    Query head ``h`` reads KV head ``h // n_rep``, as in ``repeat_kv``, so the
    ``n_rep`` heads of KV head ``g`` are contiguous: ``(B, H, S, D)`` reshapes
    to ``(B, H_kv, n_rep * S, D)`` and each group is one MatMul with its KV.
    The scores reshape back to ``(B, H, S, L)`` for the mask and softmax.
    """
    batch, num_heads, seq_len, head_dim = query.shape
    num_kv_heads, kv_len = key.shape[1], key.shape[2]
    query = query.reshape(batch, num_kv_heads, -1, head_dim)

    attn_weights = (query @ key.transpose(2, 3)) * scaling
    attn_weights = attn_weights.reshape(batch, num_heads, seq_len, kv_len)
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask

    attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    attn_weights = F.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = attn_weights.reshape(batch, num_kv_heads, -1, kv_len) @ value
    attn_output = attn_output.reshape(batch, num_heads, seq_len, head_dim)
    attn_output = attn_output.transpose(1, 2).contiguous()

    return attn_output, attn_weights


_stock_eager_attention_forward = modeling_nemotron_h.eager_attention_forward


def _eager_attention_forward(module: torch.nn.Module, *args, **kwargs):
    """The attention a module carries, else the stock one, so unpatched
    NemotronH models in the same process are unaffected."""
    attention = getattr(
        module, "eager_attention_forward", _stock_eager_attention_forward
    )
    return attention(module, *args, **kwargs)


def _patch_grouped_attention(model: PreTrainedModel) -> None:
    """Make the attention layers attend per KV head group."""
    # Any other implementation never reads the module-level eager function
    if model.config._attn_implementation != "eager":
        raise RuntimeError(
            "Grouped attention replaces eager attention; got "
            f"attn_implementation={model.config._attn_implementation!r}."
        )
    for module in model.modules():
        if isinstance(module, modeling_nemotron_h.NemotronHAttention):
            module.eager_attention_forward = grouped_attention_forward
    # NemotronHAttention.forward resolves the name at call time
    modeling_nemotron_h.eager_attention_forward = _eager_attention_forward


class NemotronHExportableMamba2Adaptation:
    """ExportableMamba2 adaptation: the Mamba2 mixers export as one graph for
    every sequence length.

    HF's scan exports with its padding fixed at the sample length, so the
    graph only runs at lengths that reshape into the same chunks. This scan
    keeps the chunk count symbolic, its inter-chunk recurrence one ONNX Scan,
    and every tensor at rank <= 4. The attention layers attend per KV head
    group, without ``repeat_kv``'s Expand, which HTP runs in float.
    """

    @classmethod
    def instantiate_model(cls, *args, **kwargs) -> PreTrainedModel:
        model = super().instantiate_model(*args, **kwargs)
        _patch_exportable_mamba2_mixers(model)
        _patch_grouped_attention(model)
        return model


def register_adaptations() -> None:
    """Register ExportableMamba2 for NemotronH.

    Called at import; also callable by tests, which run under an autouse
    fixture that wipes ``adaptation_lookup`` before each test.
    """
    YAMLConfigParser.register_adaptation(
        "ExportableMamba2", model_type="nemotron_h", required_for_export=True
    )(NemotronHExportableMamba2Adaptation)


register_adaptations()
