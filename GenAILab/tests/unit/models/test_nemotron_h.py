# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

"""NemotronH through the Generator must match HuggingFace on unpadded inputs."""

from unittest.mock import MagicMock

import pytest
import torch

modeling_nemotron_h = pytest.importorskip(
    "transformers.models.nemotron_h.modeling_nemotron_h"
)

from GenAILab.qai_hub_lm.models.base import LLM  # noqa: E402
from GenAILab.qai_hub_lm.models.generator import Generator  # noqa: E402
from GenAILab.qai_hub_lm.models.nemotron_h import _patch_mamba2_mixers  # noqa: E402
from GenAILab.qai_hub_lm.models.utils.exportable import (  # noqa: E402
    ONNXExportableModuleWithCache,
)
from GenAILab.qai_hub_lm.models.utils.layer_cache import (  # noqa: E402
    build_layer_cache_descriptors,
)

VOCAB, SEQ, CTX = 128, 8, 48
TOL = 1e-5


@pytest.fixture
def models():
    """A tiny random NemotronH with every block type, and its patched copy."""
    torch.manual_seed(0)
    config = modeling_nemotron_h.NemotronHConfig(
        vocab_size=VOCAB,
        hidden_size=64,
        intermediate_size=96,
        layers_block_type=[
            "linear_attention",
            "mlp",
            "full_attention",
            "linear_attention",
        ],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        mamba_num_heads=8,
        mamba_head_dim=8,
        ssm_state_size=16,
        n_groups=2,
        conv_kernel=4,
        chunk_size=8,
        attn_implementation="eager",
    )
    reference = modeling_nemotron_h.NemotronHForCausalLM(config).eval()
    patched = modeling_nemotron_h.NemotronHForCausalLM(config).eval()
    patched.load_state_dict(reference.state_dict())
    _patch_mamba2_mixers(patched)
    for module in reference.modules():
        if isinstance(module, modeling_nemotron_h.NemotronHMamba2Mixer):
            # Same dt clamp as the patch sets, so only the padding handling differs
            module.time_step_limit = tuple(config.time_step_limit)
    return reference, patched


@pytest.fixture
def generator(models):
    _, patched = models
    descriptors = build_layer_cache_descriptors(patched.config)
    wrapped = ONNXExportableModuleWithCache(
        patched, input_names=LLM.get_backbone_input_names(descriptors)
    ).eval()
    tokenizer = MagicMock()
    tokenizer.eos_token_id = 0
    return Generator(wrapped, tokenizer, sequence_length=SEQ, context_length=CTX)


@torch.no_grad()
def test_padded_multi_slice_prefill_matches_hf(models, generator):
    """21 tokens -> three slices of 8, the first left-padded by 3."""
    reference, _ = models
    ids = torch.randint(1, VOCAB, (1, 21))
    out = generator(input_ids=ids)
    assert (out.logits - reference(ids).logits).abs().max() < TOL


@torch.no_grad()
def test_decode_and_continuation_from_cache_match_hf(models, generator):
    """Single-token decode and a padded multi-token continuation both carry
    the Mamba2 conv / SSM state across calls."""
    reference, _ = models
    ids = torch.randint(1, VOCAB, (1, 13))
    cache = generator(input_ids=ids).past_key_values
    for new_len in (1, 1, 5):
        new = torch.randint(1, VOCAB, (1, new_len))
        ids = torch.cat([ids, new], dim=1)
        out = generator(input_ids=new, past_key_values=cache)
        cache = out.past_key_values
        expected = reference(ids).logits[:, -new_len:]
        assert (out.logits - expected).abs().max() < TOL


@torch.no_grad()
def test_patched_model_matches_hf_without_cache(models):
    """Direct calls that carry no cache keep the stock behavior."""
    reference, patched = models
    ids = torch.randint(1, VOCAB, (1, 11))
    for kwargs in ({}, {"use_cache": False}):
        expected = reference(ids, **kwargs).logits
        assert (patched(ids, **kwargs).logits - expected).abs().max() < TOL


@torch.no_grad()
def test_patch_leaves_unpatched_models_padded_generate_intact(models):
    """The mask factory is replaced module-wide; HF's own 2D-masked generate on
    an unpatched model must still run, and match a fresh unpadded generate."""
    reference, _ = models
    ids = torch.randint(1, VOCAB, (2, 6))
    attention_mask = torch.ones_like(ids)
    attention_mask[1, :2] = 0
    out = reference.generate(
        input_ids=ids,
        attention_mask=attention_mask,
        max_new_tokens=3,
        do_sample=False,
        pad_token_id=0,
    )
    unpadded = reference.generate(
        input_ids=ids[1:, 2:], max_new_tokens=3, do_sample=False, pad_token_id=0
    )
    assert torch.equal(out[1:, -3:], unpadded[:, -3:])


def test_dt_limit_follows_config(models):
    """dt is clamped to the config's limit, as in the checkpoint's own code,
    not to transformers' (time_step_min, inf) floor."""
    _, patched = models
    for module in patched.modules():
        if isinstance(module, modeling_nemotron_h.NemotronHMamba2Mixer):
            assert module.time_step_limit == tuple(patched.config.time_step_limit)
