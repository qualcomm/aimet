# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

"""Name-based description of an LLM decoder stack.

The dataclasses here are what :func:`~.topology.get_llm_topology` produces,
built entirely from ONNX names. Nothing in here holds an ``onnx_ir.Node``, so a
topology stays valid after the graph object it was derived from is gone, and can
be applied directly to a ``ModelProto``.

A consumer that needs mutable graph handles rather than names resolves one of
these onto an :class:`onnx_ir.Model` with
:func:`~.ir_adapter.resolve_topology`, which returns the ``Ir``-prefixed
counterparts in :mod:`~.ir_adapter`.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import ClassVar, Dict, List, Optional, Pattern, Union

from aimet_onnx.common.utils import AimetLogger

from aimet_onnx.llm_topology.layer_roles import (
    LinearRole,
    classify_linear_role,
)
from aimet_onnx.llm_topology.norm_detection import ActiveNorm, GroupedNorm

_logger = AimetLogger.get_area_logger(AimetLogger.LogAreas.LlmTopology)


@dataclass
class LinearGroup:
    """A norm's downstream weighted linears, together with their role split.

    ``linears`` is the coarse read group (the single source of truth): every
    weighted linear reading through one active norm. ``by_role`` is a name-based
    *partition* of ``linears`` produced by :func:`classify_linear_role` — each
    entry appears under exactly one :class:`LinearRole` (unmatched entries fall
    under :attr:`LinearRole.UNKNOWN`). Because the split is derived from
    ``linears`` at construction, the two can never disagree.

    Consumers that treat the whole group uniformly (e.g. an R1 residual-stream
    rotation) iterate ``linears``; consumers that touch one projection (e.g. R2
    rotates only V) read :meth:`role`. A role maps to a *list* because per-head
    split exports (SHA) emit one node per head, and fused exports (e.g. Phi3
    ``qkv_proj``) collapse several logical roles into a single node reported
    under a ``FUSED_*`` role.

    :param linears: Names of all weighted linears reading through one active norm.
    :param by_role: Partition of ``linears`` keyed by :class:`LinearRole`.
    """

    linears: List[str] = field(default_factory=list)
    by_role: Dict[LinearRole, List[str]] = field(default_factory=dict)

    @classmethod
    def classify(
        cls,
        linears: List[str],
        role_patterns: Optional[Dict[LinearRole, Pattern]] = None,
    ) -> "LinearGroup":
        """Build a group from ``linears``, splitting it into roles by module name."""
        return cls(linears=list(linears), by_role=split_by_role(linears, role_patterns))

    def role(self, role: LinearRole) -> List[str]:
        """Return the linears classified as ``role`` (empty list if none)."""
        return self.by_role.get(role, [])


class BlockKind(Enum):
    """What a decoder block computes between its residual-stream read and write."""

    #: Attention followed by an MLP (Llama, Qwen, Gemma, Phi, ...).
    ATTENTION = "attention"
    #: A selective state-space mixer (Mamba2): one norm, ``in_proj`` reads the
    #: residual stream, the scan, ``out_proj`` writes it back. No MLP.
    MAMBA = "mamba"
    #: Hyper-connections (Qwen4): the residual stream is several parallel streams.
    #: Attention and the MLP each read a gated mix of the streams through a grouped
    #: ``hc_norm`` and write back through a gated injection into every stream.
    HYPER_CONNECTION = "hyper_connection"
    #: Attention alone behind one norm, as in a hybrid stack (NemotronH). No MLP.
    ATTENTION_ONLY = "attention_only"
    #: An MLP alone behind one norm, as in a hybrid stack (NemotronH). No attention.
    MLP_ONLY = "mlp_only"


@dataclass
class BlockTopology:
    """Residual-stream boundaries shared by every decoder block kind.

    :param residual_input: Name of the residual-stream tensor entering the block.
    :param residual_output: Name of the residual-stream tensor leaving the block.
    """

    residual_input: Optional[str] = None
    residual_output: Optional[str] = None


@dataclass
class AttentionBlockTopology(BlockTopology):
    """Attention and MLP projections, plus dynamic attention MatMuls.

    The two weighted read groups are :class:`LinearGroup` values — each
    exposes both its coarse ``linears`` list and the fine-grained role split (see
    the ``q_proj`` / ``k_proj`` / ``v_proj`` / ``gate_proj`` / ``up_proj``
    convenience properties below). The two write projections and the dynamic
    attention MatMuls are plain lists.

    :param qkv: Attention read group — the Q/K/V (or fused QKV) projections
        reading through the block's input norm.
    :param o_proj: Name(s) of the attention-output projection writing to the residual.
    :param gate_up: MLP read group — the gate/up (or fused gate-up) projections
        reading through the post-attention norm.
    :param down_proj: Name(s) of the MLP-output projection writing to the residual.
    :param qk_matmul: Node names of the dynamic (non-weighted) Q·Kᵀ attention
        MatMul(s) — one per query head in SHA exports. Plain names, because
        nothing about these nodes beyond their identity is needed.
    :param attn_v_matmul: Node names of the dynamic (non-weighted) softmax·V
        MatMul(s).
    """

    kind: ClassVar[BlockKind] = BlockKind.ATTENTION

    qkv: LinearGroup = field(default_factory=LinearGroup)
    o_proj: List[str] = field(default_factory=list)
    gate_up: LinearGroup = field(default_factory=LinearGroup)
    down_proj: List[str] = field(default_factory=list)

    qk_matmul: List[str] = field(default_factory=list)
    attn_v_matmul: List[str] = field(default_factory=list)

    @property
    def q_proj(self) -> List[str]:
        """Query projection(s), split from ``qkv`` by module name."""
        return self.qkv.role(LinearRole.Q_PROJ)

    @property
    def k_proj(self) -> List[str]:
        """Key projection(s), split from ``qkv`` by module name."""
        return self.qkv.role(LinearRole.K_PROJ)

    @property
    def v_proj(self) -> List[str]:
        """Value projection(s), split from ``qkv`` by module name."""
        return self.qkv.role(LinearRole.V_PROJ)

    @property
    def gate_proj(self) -> List[str]:
        """Gate projection(s), split from ``gate_up`` by module name."""
        return self.gate_up.role(LinearRole.GATE_PROJ)

    @property
    def up_proj(self) -> List[str]:
        """Up projection(s), split from ``gate_up`` by module name."""
        return self.gate_up.role(LinearRole.UP_PROJ)


@dataclass
class MambaBlockTopology(BlockTopology):
    """Mamba mixer projections around the selective scan.

    :param mixer: Read group — the mixer's ``in_proj`` through the block's norm.
    :param mixer_out_proj: Name(s) of the mixer's ``out_proj`` writing to the residual.
    """

    kind: ClassVar[BlockKind] = BlockKind.MAMBA
    mixer: LinearGroup = field(default_factory=LinearGroup)
    mixer_out_proj: List[str] = field(default_factory=list)


@dataclass
class HyperConnectionBlockTopology(BlockTopology):
    """A decoder layer over ``num_streams`` parallel residual streams (Qwen4).

    Each sub-block (attention, MLP) is wrapped in a gated residual: a grouped
    ``hc_norm`` normalizes every stream, mixing linears turn it into per-channel
    gates that collapse the streams into one input, and an injection linear sets
    how strongly the sub-block's output is added back to each stream.

    Only the boundaries and the gated-residual layers are reported. The attention
    and MLP projections sit behind the gated stream mix, where no norm-to-linear
    walk reaches them, so the attention/MLP roles that
    :class:`AttentionBlockTopology` carries are not populated. A consumer that
    needs them must reject this kind.

    ``residual_input`` / ``residual_output`` bound the whole layer, including any
    work it does before its attention gated residual (Qwen4's per-layer
    embedding, which is added to the residual stream there).

    :param attn_hc_norm: Grouped norm (fused node name) of the attention gated residual.
    :param mlp_hc_norm: Grouped norm (fused node name) of the MLP gated residual.
    :param attn_mix: Linears reading the attention ``hc_norm`` (Qwen4:
        ``input_mix_weight_down`` and ``block_inject_weight``).
    :param mlp_mix: Linears reading the MLP ``hc_norm``.
    :param num_streams: Parallel residual streams (the grouped norm's group count),
        when the export's shapes are static there.
    """

    kind: ClassVar[BlockKind] = BlockKind.HYPER_CONNECTION
    attn_hc_norm: Optional[str] = None
    mlp_hc_norm: Optional[str] = None
    attn_mix: LinearGroup = field(default_factory=LinearGroup)
    mlp_mix: LinearGroup = field(default_factory=LinearGroup)
    num_streams: Optional[int] = None


@dataclass
class AttentionOnlyBlockTopology(BlockTopology):
    """Attention projections and dynamic attention MatMuls, with no MLP.

    Fields as in :class:`AttentionBlockTopology`; ``qkv`` reads through the
    block's only norm.
    """

    kind: ClassVar[BlockKind] = BlockKind.ATTENTION_ONLY
    qkv: LinearGroup = field(default_factory=LinearGroup)
    o_proj: List[str] = field(default_factory=list)
    qk_matmul: List[str] = field(default_factory=list)
    attn_v_matmul: List[str] = field(default_factory=list)


@dataclass
class MlpOnlyBlockTopology(BlockTopology):
    """MLP projections, with no attention.

    Fields as in :class:`AttentionBlockTopology`; ``gate_up`` reads through the
    block's only norm, and holds just ``up_proj`` for an ungated MLP.
    """

    kind: ClassVar[BlockKind] = BlockKind.MLP_ONLY
    gate_up: LinearGroup = field(default_factory=LinearGroup)
    down_proj: List[str] = field(default_factory=list)


#: Every concrete block topology a :class:`LlmTopology` may hold.
AnyBlockTopology = Union[
    AttentionBlockTopology,
    MambaBlockTopology,
    HyperConnectionBlockTopology,
    AttentionOnlyBlockTopology,
    MlpOnlyBlockTopology,
]


@dataclass
class LlmTopology:
    """Topology of an ONNX decoder-stack model: blocks + backbone-level roles + dims.

    :param embed_tokens: Names of the token-embedding ``Gather`` node(s) that produce
        the initial residual-stream activations.
    :param lm_head: Names of the vocabulary-projection linear(s) downstream of
        the final norm.
    :param blocks: Per-decoder-block topology in topological order.
    :param past_key_input_names: Raw ``past_key_*`` graph inputs in declaration
        order, collected tolerantly (empty for prefill-only exports without a
        KV-cache). Pairing these to ``blocks`` and validating that their count
        matches the block count are the consumer's responsibility (e.g. R3) —
        R1-only and prefill-only flows do not require KV-cache inputs.
    :param past_key_output_names: Key-cache graph outputs in declaration order.
    :param past_value_input_names: Value-cache graph inputs in declaration order.
    :param past_value_output_names: Value-cache graph outputs in declaration order.
    :param recurrent_state_input_names: Linear-attention state graph inputs
        (``conv_state_*_in``, ``recurrent_state_*_in`` and
        ``ple_conv_state_*_in``) in declaration order. Unlike the KV cache, a
        state is replaced rather than appended to on every call, and each
        input is fed the output of the same name from the previous call.
    :param recurrent_state_output_names: Linear-attention state graph outputs
        (``*_out``) in declaration order.
    :param active_norms: Active norms in topological order used to build the
        topology.
    :param grouped_norms: Grouped norms (see
        :class:`~.norm_detection.GroupedNorm`) in topological order, for
        topologies built from them (hyper-connection models); ``None`` otherwise.
        Kept apart from ``active_norms`` so that nothing that folds an active
        norm's scale can receive one.
    :param hyper_connection_mixer: Linears of the gated residual that collapses
        the parallel residual streams into one after the last block (Qwen4's
        ``hyper_connection_mixer``). Empty for models without one.
    :param hidden_size: Hidden dimension of one residual stream (``None`` if not
        inferred; :func:`~.topology.analyze_llm_topology` fills it). For
        hyper-connection blocks the residual stream is ``num_streams`` of these.
    :param head_dim: Per-head dimension (``None`` when it could not be derived,
        e.g. an export without KV-cache inputs).
    """

    embed_tokens: List[str] = field(default_factory=list)
    lm_head: List[str] = field(default_factory=list)
    blocks: List[AnyBlockTopology] = field(default_factory=list)
    past_key_input_names: List[str] = field(default_factory=list)
    past_key_output_names: List[str] = field(default_factory=list)
    past_value_input_names: List[str] = field(default_factory=list)
    past_value_output_names: List[str] = field(default_factory=list)
    recurrent_state_input_names: List[str] = field(default_factory=list)
    recurrent_state_output_names: List[str] = field(default_factory=list)
    active_norms: Optional[List[ActiveNorm]] = None
    grouped_norms: Optional[List[GroupedNorm]] = None
    hyper_connection_mixer: List[str] = field(default_factory=list)
    hidden_size: Optional[int] = None
    head_dim: Optional[int] = None


def split_by_role(
    linears: List[str],
    role_patterns: Optional[Dict[LinearRole, Pattern]] = None,
) -> Dict[LinearRole, List[str]]:
    """Classify each name in ``linears`` by module name into its fine-grained role.

    :param linears: A read group (the ``qkv`` or ``gate_up`` group), by name.
    :param role_patterns: Optional override passed to :func:`classify_linear_role`.
    :return: A mapping from every :class:`LinearRole` to the (possibly empty)
        list of linears classified as that role. Entries that do not match any
        role are logged under :attr:`LinearRole.UNKNOWN` (they remain in the
        coarse group either way).
    """
    out: Dict[LinearRole, List[str]] = {role: [] for role in LinearRole}
    for linear in linears:
        role = classify_linear_role(linear, role_patterns)
        out[role].append(linear)
        if role is LinearRole.UNKNOWN:
            _logger.debug(
                "Linear '%s' did not match any known role pattern; left "
                "un-split (still present in its coarse read group).",
                linear,
            )
    return out


__all__ = [
    "AnyBlockTopology",
    "AttentionBlockTopology",
    "AttentionOnlyBlockTopology",
    "BlockKind",
    "BlockTopology",
    "HyperConnectionBlockTopology",
    "LinearGroup",
    "LlmTopology",
    "MambaBlockTopology",
    "MlpOnlyBlockTopology",
    "split_by_role",
]
