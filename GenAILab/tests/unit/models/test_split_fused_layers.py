# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

"""Parity tests for the Phi-3 SplitFusedLayers adaptation against HuggingFace."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers.models.phi3.modeling_phi3")

from transformers import DynamicCache, Phi3Config, Phi3ForCausalLM  # noqa: E402

from GenAILab.qai_hub_lm.transforms.base import AdaptedModule  # noqa: E402
from GenAILab.qai_hub_lm.transforms.split_fused_layers import (  # noqa: E402
    SplitFusedPhi3Attention,
    enable_split_fused_phi3,
)

VOCAB = 128


def _config():
    return Phi3Config(
        vocab_size=VOCAB,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        pad_token_id=0,
    )


def _models():
    torch.manual_seed(0)
    stock = Phi3ForCausalLM(_config()).eval()
    with enable_split_fused_phi3():
        split = Phi3ForCausalLM(_config()).eval()
    split.load_state_dict(stock.state_dict())
    for module in split.modules():
        if isinstance(module, AdaptedModule):
            module.adapt()
    return stock, split


def test_attention_is_split():
    _, split = _models()
    attn = split.model.layers[0].self_attn
    assert isinstance(attn, SplitFusedPhi3Attention)
    assert not hasattr(attn, "qkv_proj")


def test_logits_match_stock():
    stock, split = _models()
    input_ids = torch.randint(1, VOCAB, (2, 12))
    with torch.no_grad():
        ref = stock(input_ids).logits
        out = split(input_ids).logits
    torch.testing.assert_close(out, ref)


def test_cached_decode_matches_stock():
    """Decode reads the prefill's keys, so a cache the split attention never
    writes to (e.g. under a renamed cache kwarg) diverges from stock here."""
    stock, split = _models()
    input_ids = torch.randint(1, VOCAB, (2, 12))
    prefill, decode = input_ids[:, :-1], input_ids[:, -1:]

    logits = {}
    with torch.no_grad():
        for name, model in (("stock", stock), ("split", split)):
            cache = DynamicCache()
            model(prefill, past_key_values=cache, use_cache=True)
            assert cache.get_seq_length() == prefill.shape[1]
            logits[name] = model(decode, past_key_values=cache, use_cache=True).logits

        full = stock(input_ids).logits[:, -1:]

    torch.testing.assert_close(logits["split"], logits["stock"])
    torch.testing.assert_close(logits["split"], full, rtol=1e-4, atol=1e-4)
