# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

"""ExportableQSA adaptation for Qwen4-Exp models.

Replaces ``Qwen4ExpTextQSAIndexer.forward`` with a vectorized equivalent that
torch.jit.trace, dynamo and quantsim can capture. The stock forward loops over
every (batch, query) pair in Python, calling ``k_layernorm`` once per query and
sizing tensors from ``nonzero``, and builds its mask with a bool-valued
``scatter`` that torch.jit.trace cannot record.

The rewrite relies on the visible keys of every query being a prefix, in key
order, of the keys visible to any query. This holds for causal masks with
padding, with or without a KV cache. Under it a key's rank among the visible
keys is the same for every query, so the compressed key blocks are shared and
only the number of complete blocks differs per query. Blocks are pooled once,
scored for all queries in one matmul, and selected with a fixed-k topk in which
blocks a query cannot see are scored ``-inf``. Outside tracing the prefix
property is checked and a mask that breaks it raises.

Attention then reads only the keys some query selected. Each query selects at
most ``budget + ratio - 1`` keys (its top blocks plus a partial tail block), so
a call with ``S`` queries needs at most ``min(KV, S * (budget + ratio - 1))``
of them. Keys and values are gathered to that fixed width, and the mask with
them, before the attention matmuls. Attention sums over keys, so their order
does not matter, and gathered keys no query selected stay masked. At decode
(``S = 1``) this cuts attention to the token budget; for long prefills the
width reaches ``KV`` and the gather is skipped where shapes are static.

The carried state is the indexer's raw per-token keys plus the position ids of
every cached token, both append-only, rather than the pooled groups and
rewritten partial group transformers caches. The HF cache has no slot for
either, so they travel beside it in the ``carried_states`` kwarg (a
``CarriedStates``), which the model threads down to the attention layers. The
text model's forward is wrapped to prepend the cached position ids, so the
indexer sees position embeddings for every key, and ``create_compression_mask``
passes the Generator's 4D mask through. HF-style calls with a 2D padding mask
still get the stock cumulative-count mask, which the attention forward expands;
decoding across such calls means passing the same ``carried_states`` each time.

Requires transformers >= 5.27, where the indexer gained its compressed cache.
"""

from __future__ import annotations

import functools
import math
import types

import torch
import transformers
from packaging import version
from transformers import PreTrainedModel

from GenAILab.bench.yaml_config_parser import YAMLConfigParser
from GenAILab.qai_hub_lm.models.utils.layer_cache import (
    PAST_POSITION_IDS,
    CarriedStates,
    build_layer_cache_descriptors,
    indexer_key_name,
)
from GenAILab.qai_hub_lm.transforms.qwen4_modeling import (
    modeling_of,
    qwen4_classes,
    qwen4_modeling_modules,
)

#: First transformers release whose Qwen4-Exp indexer this module mirrors.
MIN_TRANSFORMERS_VERSION = "5.27.0"


def exportable_qsa_indexer_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor,
    carried_states: CarriedStates | None = None,
) -> torch.Tensor:
    """Replacement for ``Qwen4ExpTextQSAIndexer.forward`` returning a mask.

    The stock forward returns the selected KV indices; this returns the mask of
    the selected keys instead, in ``attention_mask``'s dtype.

    :param position_embeddings: ``(cos, sin)`` of every key, ``(B, KV, R)``: the
        cached tokens' followed by the current ones'
    :param attention_mask: ``(B, 1, S, KV)`` bool or additive float mask
    :param carried_states: Holds this layer's raw indexer keys, to which the
        current tokens' are appended; ``None`` for an uncached call
    """
    apply_rotary_pos_emb = modeling_of(self).apply_rotary_pos_emb

    batch_size, seq_length, _ = hidden_states.shape
    ratio = self.compress_ratio
    hidden_shape = (batch_size, seq_length, -1, self.index_head_dim)
    full_cos, full_sin = position_embeddings
    current_cos, current_sin = (
        full_cos[:, -seq_length:, :],
        full_sin[:, -seq_length:, :],
    )

    qk = self.index_qk_proj(hidden_states)
    q, token_k = torch.split(
        qk,
        [
            self.index_n_heads * self.index_head_dim,
            self.index_kv_heads * self.index_head_dim,
        ],
        dim=-1,
    )
    q, raw_keys = q.reshape(*hidden_shape), token_k.reshape(*hidden_shape).squeeze(2)
    q = self.q_layernorm(q)
    q = apply_rotary_pos_emb(q, cos=current_cos, sin=current_sin, unsqueeze_dim=2)

    if carried_states is not None:
        raw_keys = carried_states.append(indexer_key_name(self.layer_idx), raw_keys)

    # [B, S, KV]
    visible = (
        attention_mask if attention_mask.dtype == torch.bool else attention_mask == 0
    )[:, 0]
    kv_length = visible.shape[-1]
    num_blocks = kv_length // ratio

    if not (torch.jit.is_tracing() or torch.compiler.is_compiling()):
        if not raw_keys.shape[1] == full_cos.shape[1] == kv_length:
            raise ValueError(
                f"ExportableQSA needs one indexer key ({raw_keys.shape[1]}), one "
                f"position embedding ({full_cos.shape[1]}) and one mask column "
                f"({kv_length}) per key. Cached positions are prepended by the "
                "wrapped text model forward; see _patch_qsa_instances."
            )

    # Rank of each key among the keys visible to any query
    any_visible = visible.any(dim=1)
    rank = (torch.cumsum(any_visible.to(torch.int64), dim=-1) - 1).clamp(min=0)
    num_visible = visible.sum(dim=-1, keepdim=True)

    if not (torch.jit.is_tracing() or torch.compiler.is_compiling()):
        if not torch.equal(
            visible, any_visible.unsqueeze(1) & (rank.unsqueeze(1) < num_visible)
        ):
            raise ValueError(
                "ExportableQSA requires the keys visible to each query to be a prefix "
                "of the keys visible to any query, as with causal masks with padding."
            )

    # Key positions in rank order: visible keys first, then the rest
    kv_positions = torch.arange(kv_length, device=visible.device)
    order = torch.argsort(
        kv_positions + kv_length * (~any_visible).to(torch.int64), dim=-1
    )
    block_positions = order[:, : num_blocks * ratio]

    key_groups = torch.gather(
        raw_keys, 1, block_positions.unsqueeze(-1).expand(-1, -1, raw_keys.shape[-1])
    ).view(batch_size, num_blocks, ratio, self.index_head_dim)
    pooled_keys = key_groups.float().mean(dim=2).to(raw_keys.dtype)
    pooled_keys = self.k_layernorm(pooled_keys)

    group_starts = block_positions[:, ::ratio]
    full_cos = full_cos.expand(batch_size, -1, -1)
    full_sin = full_sin.expand(batch_size, -1, -1)
    rope_index = group_starts.unsqueeze(-1).expand(-1, -1, full_cos.shape[-1])
    block_keys = apply_rotary_pos_emb(
        pooled_keys.unsqueeze(2),
        cos=torch.gather(full_cos, 1, rope_index),
        sin=torch.gather(full_sin, 1, rope_index),
        unsqueeze_dim=2,
    ).squeeze(2)

    # [B, S, H, NB] -> [B, S, NB]
    scores = torch.matmul(q.float(), block_keys.float().transpose(-1, -2).unsqueeze(1))
    scores = torch.relu(scores).sum(dim=2) / math.sqrt(self.index_head_dim)

    # Each query selects among its complete blocks only
    num_complete = num_visible // ratio
    block_ids = torch.arange(num_blocks, device=visible.device)
    scores = scores.masked_fill(block_ids >= num_complete, float("-inf"))
    # Like the stock indexer, the token budget buys budget // ratio blocks.
    # sym_min keeps the extent symbolic under dynamo; jit.trace passes sizes as tensors
    block_topk = self.token_budget // ratio
    if isinstance(num_blocks, torch.SymInt):
        topk = torch.sym_min(block_topk, num_blocks)
    else:
        topk = min(block_topk, num_blocks)
    top_blocks = scores.topk(topk, dim=-1).indices
    # One extra False slot for keys outside any complete block
    selected_blocks = torch.zeros(
        (batch_size, seq_length, num_blocks + 1),
        dtype=torch.bool,
        device=visible.device,
    ).scatter(-1, top_blocks, top_blocks < num_complete)

    # Tokens of the selected blocks, plus the tail that does not fill a block
    token_block = (
        (rank // ratio).clamp(max=num_blocks).unsqueeze(1).expand(-1, seq_length, -1)
    )
    in_selected_block = torch.gather(selected_blocks, -1, token_block)
    in_tail = rank.unsqueeze(1) >= num_complete * ratio
    selected_token_mask = (visible & (in_selected_block | in_tail)).unsqueeze(1)

    if attention_mask.is_floating_point():
        min_dtype = torch.finfo(attention_mask.dtype).min
        selected_token_mask = torch.where(
            selected_token_mask, attention_mask.new_zeros(()), min_dtype
        )

    return selected_token_mask


def _gather_selected_keys(
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    attention_mask: torch.Tensor,
    max_selected: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gather keys, values and mask down to the keys any query can attend to.

    :param key_states: ``(B, H_kv, KV, D)``, before ``repeat_kv``
    :param value_states: ``(B, H_kv, KV, D_v)``
    :param attention_mask: ``(B, 1, S, KV)``, combined causal and indexer mask
    :param max_selected: Upper bound on the keys one query attends to
    :return: The three inputs with ``KV`` reduced to the gather width
    """
    batch_size, num_heads, kv_length, _ = key_states.shape
    seq_length = attention_mask.shape[2]
    if isinstance(kv_length, torch.SymInt) or isinstance(seq_length, torch.SymInt):
        width = torch.sym_min(kv_length, seq_length * max_selected)
    else:
        width = min(kv_length, seq_length * max_selected)
        if width == kv_length:
            return key_states, value_states, attention_mask

    attended = (
        attention_mask if attention_mask.dtype == torch.bool else attention_mask == 0
    )
    # Every key some query attends to ranks above every key none does
    any_attended = attended.any(dim=2)[:, 0].to(torch.float32)
    kv_index = any_attended.topk(width, dim=-1).indices  # (B, W)

    # index_select over flattened rows exports as Gather rather than GatherElements
    row_offsets = (
        torch.arange(batch_size * num_heads, device=kv_index.device) * kv_length
    ).view(batch_size, num_heads, 1)
    rows = (kv_index.unsqueeze(1) + row_offsets).reshape(-1)

    def gather_kv(states: torch.Tensor) -> torch.Tensor:
        head_dim = states.shape[-1]
        flat = states.reshape(batch_size * num_heads * kv_length, head_dim)
        return flat.index_select(0, rows).view(batch_size, num_heads, width, head_dim)

    mask_offsets = (torch.arange(batch_size, device=kv_index.device) * kv_length).view(
        batch_size, 1
    )
    mask_rows = (kv_index + mask_offsets).reshape(-1)
    flat_mask = (
        attention_mask[:, 0].transpose(1, 2).reshape(batch_size * kv_length, seq_length)
    )
    gathered_mask = (
        flat_mask.index_select(0, mask_rows)
        .view(batch_size, width, seq_length)
        .transpose(1, 2)
        .unsqueeze(1)
    )
    return gather_kv(key_states), gather_kv(value_states), gathered_mask


def _mask_from_counts(counts: torch.Tensor, seq_length: int) -> torch.Tensor:
    """Expand ``create_compression_mask``'s counts into a ``(B, 1, S, KV)`` bool mask.

    ``counts`` holds, right-aligned, the number of real tokens before each KV
    position: ``(B, KV + 1)``, negative over unused static capacity. A key is
    real where the count steps up; a real query sees the real keys up to its own
    position, and a padding query sees none, as in the stock indexer.
    """
    counts = torch.atleast_2d(counts)
    real = (counts[:, 1:] > counts[:, :-1]) & (counts[:, 1:] > 0)  # (B, KV)
    kv_length = real.shape[-1]
    key_positions = torch.arange(kv_length, device=counts.device)
    query_positions = key_positions[kv_length - seq_length :]
    causal = key_positions <= query_positions.unsqueeze(-1)  # (S, KV)
    visible = causal & real.unsqueeze(1) & real[:, -seq_length:].unsqueeze(-1)
    return visible.unsqueeze(1)


def exportable_qsa_attention_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor,
    cache=None,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """``Qwen4ExpTextAttention.forward`` with keys gathered to the indexer's selection.

    :param position_embeddings: ``(cos, sin)`` of every key, cached then current
    :param attention_mask: The Generator's ``(B, 1, S, KV)`` mask, or the stock
        ``(B, KV + 1)`` cumulative counts of an HF-style call
    :param kwargs: ``carried_states`` for the indexer; the rest go to the
        attention function
    """
    modeling = modeling_of(self)
    ALL_ATTENTION_FUNCTIONS = modeling.ALL_ATTENTION_FUNCTIONS
    apply_rotary_pos_emb = modeling.apply_rotary_pos_emb
    eager_attention_forward = modeling.eager_attention_forward

    carried_states = kwargs.pop("carried_states", None)
    full_position_embeddings = position_embeddings
    position_embeddings = (
        x[:, -hidden_states.shape[1] :, :] for x in position_embeddings
    )
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    query_states, gate = torch.chunk(
        self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2), 2, dim=-1
    )
    gate = gate.reshape(*input_shape, -1)

    query_states = self.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
    key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(
        1, 2
    )
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

    cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

    if cache is not None:
        key_states, value_states = cache.update(
            key_states, value_states, self.layer_idx
        )

    from_counts = attention_mask.dim() == 2
    if from_counts:
        attention_mask = _mask_from_counts(attention_mask, input_shape[1])
    attention_mask = attention_mask[..., : key_states.shape[-2]]

    selected_token_mask = self.indexer(
        hidden_states, full_position_embeddings, attention_mask, carried_states
    )
    if attention_mask.is_floating_point():
        attention_mask = attention_mask + selected_token_mask
    else:
        attention_mask = attention_mask & selected_token_mask
    if from_counts and self.config._attn_implementation != "sdpa":
        # As ``build_attention_mask_from_topk``: bool for SDPA, additive otherwise
        attention_mask = torch.where(
            attention_mask,
            torch.zeros((), dtype=query_states.dtype, device=query_states.device),
            torch.finfo(query_states.dtype).min,
        )

    key_states, value_states, attention_mask = _gather_selected_keys(
        key_states,
        value_states,
        attention_mask,
        self.indexer.token_budget + self.indexer.compress_ratio - 1,
    )

    attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, eager_attention_forward
    )
    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=0.0 if not self.training else self.attention_dropout,
        scaling=self.scaling,
        **kwargs,
    )

    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = attn_output * torch.sigmoid(gate)
    attn_output = self.o_proj(attn_output)
    return attn_output, attn_weights


def _mrope_position_ids(position_ids: torch.Tensor, batch_size: int) -> torch.Tensor:
    """Normalize position ids to ``(3, B, S)`` as ``Qwen4ExpTextModel.forward`` does."""
    if position_ids.dim() == 1:
        return position_ids.view(1, 1, -1).expand(3, batch_size, -1)
    if position_ids.dim() == 2:
        return position_ids.unsqueeze(0).expand(3, -1, -1)
    if position_ids.shape[0] == 4:  # text positions first, then the 3 mrope axes
        return position_ids[1:]
    if position_ids.shape[0] == 1:
        return position_ids.expand(3, -1, -1)
    return position_ids


def _with_cached_positions(forward):
    """Wrap a ``Qwen4ExpTextModel.forward`` to embed cached and current positions.

    The stock forward embeds only the current tokens' positions, keeping the
    cached keys' rope in its compressed cache. ExportableQSA ropes key blocks
    from raw keys instead, so this appends the current position ids to the
    carried ones and hands the stock forward position ids for every key, with
    ``carried_states`` for its attention layers. Only the indexer reads the
    cached part: the attention forward slices the embeddings back to the
    current tokens, and the other layers do not rope.

    Without ``carried_states`` a fresh one is made, which is only correct while
    the cache is empty: decoding across HF-style calls passes the same one.
    """
    model = forward.__self__
    descriptors = build_layer_cache_descriptors(model.config)
    # A QSA layer's cache length is its KV length; a linear layer's is a counter
    qsa_layer = next(
        (d.layer_idx for d in descriptors if d.indexer_head_dim is not None), None
    )
    if qsa_layer is None:  # nothing to carry
        return forward

    @functools.wraps(forward)
    def wrapped(
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        past_key_values=None,
        carried_states=None,
        **kwargs,
    ):
        if cache is None:
            cache = past_key_values
        if carried_states is None:
            if cache is not None and cache.get_seq_length(qsa_layer) > 0:
                raise ValueError(
                    "ExportableQSA: the cache holds tokens but no carried_states was "
                    "passed. Pass the CarriedStates of the calls that filled it."
                )
            carried_states = CarriedStates(descriptors)
        tokens = input_ids if inputs_embeds is None else inputs_embeds
        batch_size, seq_length = tokens.shape[:2]

        if position_ids is None:
            past = carried_states.get(PAST_POSITION_IDS)
            past_length = 0 if past is None else past.shape[-1]
            position_ids = torch.arange(seq_length, device=tokens.device) + past_length
        position_ids = _mrope_position_ids(position_ids, batch_size).to(torch.int64)
        # The carried state is batch-first, (B, 3, KV); the model's is (3, B, KV)
        position_ids = carried_states.append(
            PAST_POSITION_IDS, position_ids.transpose(0, 1)
        ).transpose(0, 1)

        return forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            carried_states=carried_states,
            **kwargs,
        )

    wrapped._exportable_qsa = True
    return wrapped


def _passthrough_4d_compression_mask(create_compression_mask):
    """Wrap ``create_compression_mask`` to pass a 4D mask through unchanged.

    The stock function turns a 2D padding mask into cumulative counts and fails
    on the Generator's 4D mask, which ExportableQSA consumes directly. 2D masks
    still get the stock counts, so unpatched models in the process are unaffected.
    """

    @functools.wraps(create_compression_mask)
    def wrapped(*args, attention_mask=None, **kwargs):
        if attention_mask is not None and attention_mask.dim() == 4:
            return attention_mask
        return create_compression_mask(*args, attention_mask=attention_mask, **kwargs)

    wrapped._exportable_qsa = True
    return wrapped


def _check_transformers_version() -> None:
    if version.parse(transformers.__version__) < version.parse(
        MIN_TRANSFORMERS_VERSION
    ):
        raise RuntimeError(
            f"ExportableQSA requires transformers>={MIN_TRANSFORMERS_VERSION}, found "
            f"{transformers.__version__}: it mirrors that release's Qwen4-Exp indexer."
        )


def _patch_qsa_instances(model: PreTrainedModel) -> None:
    _check_transformers_version()
    indexers = qwen4_classes("QSAIndexer")
    attentions = qwen4_classes("Attention")
    text_models = qwen4_classes("Model")

    patched = 0
    for module in model.modules():
        if isinstance(module, indexers):
            module.forward = types.MethodType(exportable_qsa_indexer_forward, module)
            patched += 1
        elif isinstance(module, attentions):
            module.forward = types.MethodType(exportable_qsa_attention_forward, module)
        elif isinstance(module, text_models):
            if not getattr(module.forward, "_exportable_qsa", False):
                module.forward = _with_cached_positions(module.forward)
    has_qsa_layers = any(
        d.indexer_head_dim is not None
        for d in build_layer_cache_descriptors(model.config)
    )
    if has_qsa_layers and not patched:
        raise RuntimeError(
            "ExportableQSA found no Qwen4 QSA indexer to patch although the config "
            "has QSA layers; the model is not built from a transformers Qwen4 "
            "modeling package this adaptation knows."
        )

    # Each modeling package imports its own copy of ``create_compression_mask``
    for modeling in qwen4_modeling_modules():
        if not getattr(modeling.create_compression_mask, "_exportable_qsa", False):
            modeling.create_compression_mask = _passthrough_4d_compression_mask(
                modeling.create_compression_mask
            )


class Qwen4ExpExportableQSAAdaptation:
    """Makes the Qwen4-Exp QSA indexer traceable and exportable."""

    @classmethod
    def instantiate_model(cls, *args, **kwargs) -> PreTrainedModel:
        model = super().instantiate_model(*args, **kwargs)
        _patch_qsa_instances(model)
        return model


_QSA_MODEL_TYPES = ("qwen4_exp", "qwen4_exp_text", "qwen4_moe", "qwen4_moe_text")


def register_adaptations() -> None:
    """Register ExportableQSA for every Qwen4-Exp model type.

    Also called by tests, which run under a fixture that wipes the registry.
    """
    for model_type in _QSA_MODEL_TYPES:
        YAMLConfigParser.register_adaptation(
            "ExportableQSA", model_type=model_type, required_for_export=True
        )(Qwen4ExpExportableQSAAdaptation)


register_adaptations()


# ---------------------------------------------------------------------------
# Hardening-time graph passes (specification -- not implemented here)
# ---------------------------------------------------------------------------
#
# One export serves prefill and decode: the query length S is symbolic. Fixing
# it ("hardening", e.g. S = 128 and S = 1) makes parts of the QSA graph
# provably dead or provably trivial, but only per specialization, so the
# removal has to happen after hardening rather than in the forward (branching
# on S would specialize the axis). Both specializations still come from one
# export and one set of encodings.
#
# The constraints of the ExportableLinearAttention passes apply here too: run
# after quantsim export (renaming or deleting nodes changes the tensor names
# encodings are keyed on), and keep the rewritten region unquantized -- the
# index arithmetic below (``Range``, ``CumSum``, ``Less``, ``Where``, ``TopK``
# indices, ``Gather`` index inputs) carries no activations and must not carry
# QDQ, or constant propagation stops at the first QDQ pair.
#
# Facts the passes rest on, each checked on the Generator's real masks:
#
#   (A) If the cache holds at most ``budget`` keys (CL <= budget), every
#       complete block is selected, so the indexer's mask equals the visible
#       mask: the indexer is the identity.
#   (B) The keys visible to any query are [one contiguous cached run] ++ [the
#       current chunk's real tokens], with the chunk's left padding between
#       them -- not one contiguous suffix of the KV axis.
#   (D) A query selects at most ``budget + ratio - 1`` keys.
#
# ===========================================================================
# Pass 0 -- Harden the symbolic dims                            PREREQUISITE
# ===========================================================================
#
# As for ExportableLinearAttention: evaluate every boundary ``dim_param`` with
# S bound (the gather width appears as ``Min(KV, S * (budget + ratio - 1))``),
# strip stale symbolic shapes, re-run shape inference.
#
# ===========================================================================
# Pass 1 -- Constant-fold                                       PREREQUISITE
# ===========================================================================
#
# ``ORT_ENABLE_BASIC`` folds the shape arithmetic: the block count, the TopK
# ``k`` (``Min(block_topk, KV // ratio)``) and the gather width all become
# literals.
#
# ===========================================================================
# Pass 2 -- Drop the full-width attention gather               PREFILL
# ===========================================================================
#
# ``_gather_selected_keys`` returns its inputs untouched when the width equals
# KV, but only when shapes are static at trace time; the dynamic export keeps
# the gather. Once S is fixed, a width that folded to KV (measured: S = 128 at
# CL = 4096, budget 2048, ratio 4) makes it a no-op that still costs a TopK
# over KV and three Gathers (K, V, mask).
#
# Rewrite: when the gathered width equals the KV extent, replace the gathered
# K, V and mask by their sources and delete the TopK, its Range/offset
# arithmetic and the three Gathers. Attention sums over keys, so the order
# the TopK would have imposed does not matter.
#
# How to find it: the TopK whose input is the reduced ``any_attended`` row
# (B, KV) and whose ``k`` folded to KV, feeding index arithmetic into exactly
# three Gathers. Do not match on names. Safe as a no-op at decode, where the
# width (2051 in the measurement above) is below KV.
#
# ===========================================================================
# Pass 3 -- Delete the indexer when CL <= budget                ANY S
# ===========================================================================
#
# By (A), the selected-token mask equals the visible mask, so
# ``attention_mask + selected_token_mask`` (float) adds zero to every visible
# position and only re-masks positions that are already masked. Replace the
# combined mask by ``attention_mask`` and delete the indexer subgraph: the
# indexer q/k projection, both layernorms, block pooling, block RoPE, the
# scoring matmul and both TopKs. The indexer keys are still written to the
# cache, so the cache layout does not change.
#
# Not bit-exact. Already-masked positions lose the extra ``finfo.min``: under
# the Generator's -100 mask their softmax weight goes from 0 back to ~1e-43,
# far below anything a quantized graph resolves. (Where the base mask is
# itself ``finfo.min``, the sum is ``-inf``, which is one more reason the pass
# should drop it rather than keep it.)
#
# Guard: CL // ratio <= budget // ratio, read off the folded block count and
# TopK ``k``. Configs with CL > budget keep the indexer.
#
# ===========================================================================
# Pass 4 -- Replace the rank argsort                           DO NOT
# ===========================================================================
#
# The rank order (visible keys first) is computed with an argsort over KV,
# which exports as a TopK of k = KV. It is tempting to replace it with a
# rotation (a Gather with a computed offset), but by (B) the visible keys are
# two runs separated by padding, not one suffix, so a rotation is wrong for
# 50 of the 134 Generator calls measured. A sound rewrite needs the two run
# boundaries: concat(range(cached run), range(current chunk's real tokens)).
# That is two Ranges and a Concat instead of a TopK over KV; worth it only if
# the TopK shows up on target.
