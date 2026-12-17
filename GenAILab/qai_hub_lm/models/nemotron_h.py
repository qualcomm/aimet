# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

"""Shared NemotronH (hybrid Mamba2 / MLP / attention) model mixin."""

import types

import torch
import torch.nn.functional as F
from transformers import PretrainedConfig, PreTrainedModel
from transformers.cache_utils import Cache
from transformers.models.nemotron_h import modeling_nemotron_h

from GenAILab.qai_hub_lm.models.utils.compat import linear_attention_states
from GenAILab.qai_hub_lm.transforms.exportable_linear_attention import (
    _conv_with_state,
    _real_token_mask,
    _real_token_recurrent_attn_mask,
)


def padded_mamba2_forward(
    self: modeling_nemotron_h.NemotronHMamba2Mixer,
    hidden_states: torch.Tensor,
    cache: Cache | None = None,
    attention_mask: torch.Tensor | None = None,
    cache_params: Cache | None = None,
    **kwargs,
) -> torch.Tensor:
    """NemotronHMamba2Mixer.forward for the generator's padded, fixed-length calls.

    The generator pads every call to the sequence length, also after the
    first, so padding can sit between the carried states and the real tokens.
    The stock forward assumes it never does: its conv reads zeros instead of the
    carried history, and its pad positions keep dt >= time_step_min, so each
    one decays the carried SSM state. Here the conv takes the history next to
    the real tokens (_conv_with_state), and dt is zeroed at pad
    positions, so they neither decay the state nor feed it. Outputs at pad
    positions are left unmasked; the generator discards them.
    """
    # transformers 5.27 renamed ``cache_params`` to ``cache``; the stock forward
    # accepts both through ``deprecate_kwarg``, so this replacement does too.
    if cache is None:
        cache = cache_params
    if cache is None or not cache.has_previous_state(self.layer_idx):
        # Nothing carried (a direct call, not the generator's), so no padding
        # sits before the real tokens and the stock forward is exact
        return type(self).forward(self, hidden_states, cache, attention_mask, **kwargs)
    batch_size, seq_len, _ = hidden_states.shape
    dtype = hidden_states.dtype
    conv_state, recurrent_state = linear_attention_states(cache.layers[self.layer_idx])
    mask = _real_token_mask(attention_mask, batch_size, seq_len, hidden_states)

    projected_states = self.in_proj(hidden_states)
    gate, hidden_states_B_C, dt = projected_states.split(
        [self.intermediate_size, self.conv_dim, self.num_heads], dim=-1
    )

    hidden_states_B_C, new_conv_state = _conv_with_state(
        hidden_states_B_C.transpose(1, 2), conv_state, mask, self.conv1d
    )
    cache.update_conv_state(new_conv_state, self.layer_idx)
    hidden_states, B, C = torch.split(
        hidden_states_B_C.transpose(1, 2),
        [
            self.intermediate_size,
            self.n_groups * self.ssm_state_size,
            self.n_groups * self.ssm_state_size,
        ],
        dim=-1,
    )

    # Softplus in fp32: its export has a Greater, which ORT has no bfloat16
    # kernel for; the scan computes in fp32 anyway
    dt = F.softplus(dt.float() + self.dt_bias.float())
    dt = dt.clamp(*self.time_step_limit) * mask[..., None]

    scan_output, final_state = self.mamba2_chunk_scan(
        hidden_states.view(batch_size, seq_len, self.num_heads, self.head_dim),
        dt,
        -torch.exp(self.A_log.float()),
        B.view(batch_size, seq_len, self.n_groups, self.ssm_state_size),
        C.view(batch_size, seq_len, self.n_groups, self.ssm_state_size),
        chunk_size=self.chunk_size,
        D=self.D,
        initial_states=recurrent_state,
    )
    cache.update_recurrent_state(final_state, self.layer_idx)

    scan_output = self.norm(scan_output.reshape(batch_size, seq_len, -1), gate)
    return self.out_proj(scan_output.to(dtype))


def _reference_mamba2_chunk_scan(
    hidden_states: torch.Tensor, *args, chunk_size: int, **kwargs
) -> tuple[torch.Tensor, torch.Tensor]:
    """HF's scan dispatch, as in the stock forward: the torch scan unless
    mamba_ssm is installed and the inputs are on CUDA."""
    return modeling_nemotron_h.mamba2_chunk_scan(
        hidden_states,
        *args,
        # Exact at any chunk size; capping it keeps decode from padding to a full chunk
        chunk_size=min(hidden_states.shape[1], chunk_size),
        **kwargs,
        return_final_states=True,
    )


# Earlier transformers (e.g. 5.7, which aimet's tests pin) lack this factory.
# ImportError, not AttributeError, lets the backends' optional imports skip
# NemotronH there
if not hasattr(modeling_nemotron_h, "create_recurrent_attention_mask"):
    raise ImportError(
        "GenAILab's NemotronH needs a later transformers, with "
        "modeling_nemotron_h.create_recurrent_attention_mask."
    )
_stock_recurrent_attention_mask = modeling_nemotron_h.create_recurrent_attention_mask


def _recurrent_attention_mask(
    config: PretrainedConfig,
    inputs_embeds: torch.Tensor,
    attention_mask: torch.Tensor | None,
    *args,
    **kwargs,
) -> torch.Tensor | None:
    """Reduce the generator's 4D mask to the 2D padding mask the Mamba2 mixers
    read; any other mask goes to the stock factory, so unpatched NemotronH
    models in the same process are unaffected."""
    if attention_mask is not None and attention_mask.dim() == 4:
        return _real_token_recurrent_attn_mask(
            config, inputs_embeds, attention_mask, *args, **kwargs
        )
    return _stock_recurrent_attention_mask(
        config, inputs_embeds, attention_mask, *args, **kwargs
    )


def _patch_mamba2_mixers(model: PreTrainedModel) -> None:
    """Make the Mamba2 mixers honor the generator's padding."""
    for module in model.modules():
        if isinstance(module, modeling_nemotron_h.NemotronHMamba2Mixer):
            # _conv_with_state applies SiLU itself
            if module.activation != "silu":
                raise NotImplementedError(
                    f"Mamba2 conv activation {module.activation!r} is not supported."
                )
            module.forward = types.MethodType(padded_mamba2_forward, module)
            # Called with dt prepared and chunk_size as an upper bound on the
            # chunk extent; ExportableMamba2 swaps in the exportable scan.
            # Calls without carried state take the stock forward instead
            module.mamba2_chunk_scan = _reference_mamba2_chunk_scan
            # NVIDIA's checkpoint code clamps dt to the config's time_step_limit,
            # (0, inf), so use that; transformers >= 5.20 instead floors dt at
            # time_step_min, and about a fifth of dt values fall under that floor
            module.time_step_limit = tuple(model.config.time_step_limit)

    # The stock factory drops the generator's 4D mask
    modeling_nemotron_h.create_recurrent_attention_mask = _recurrent_attention_mask


class NemotronHMixin:
    # Use transformers' native NemotronH, not the checkpoint's remote (NVIDIA)
    # classes, whose config has no ``layer_types``
    trust_remote_code = False

    @staticmethod
    def use_dynamo_export() -> bool:
        # The cache writes the Mamba conv and SSM states in place (copy_),
        # which the TorchScript exporter fails on ("aten::copy ... is not
        # supported"); dynamo functionalizes them
        return True

    @classmethod
    def instantiate_model(cls, *args, **kwargs) -> PreTrainedModel:
        model = super().instantiate_model(*args, **kwargs)
        if "moe" in model.config.layer_types:
            # Unvalidated: their cache layout and experts are not wired up yet
            raise NotImplementedError("NemotronH MoE checkpoints are not supported.")
        _patch_mamba2_mixers(model)
        return model
