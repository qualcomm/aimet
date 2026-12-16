# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

"""Quantized NemotronH modules"""

import torch
from aimet_torch.nn.true_quant import QuantizationMixin

try:
    from transformers.models.nemotron_h import modeling_nemotron_h
except ImportError as exc:
    raise ImportError(
        "aimet_torch.nn.transformers.models.nemotron_h.modeling_nemotron_h cannot be imported. "
        "Please make sure that you have a transformers version with NemotronH support installed "
        "in your environment."
    ) from exc

from aimet_torch.onnx_utils import map_torch_types_to_onnx

__all__ = ["QuantizedNemotronHRMSNorm"]

# Map NemotronHRMSNorm to ONNX RMSNormalization so that
# quantsim config for RMSNormalization will be applied to NemotronHRMSNorm
map_torch_types_to_onnx[modeling_nemotron_h.NemotronHRMSNorm] = ["RMSNormalization"]


@QuantizationMixin.implements(modeling_nemotron_h.NemotronHRMSNorm)
class QuantizedNemotronHRMSNorm(
    QuantizationMixin, modeling_nemotron_h.NemotronHRMSNorm
):
    """Quantized NemotronH RMSNorm"""

    def __quant_init__(self):
        super().__quant_init__()

        self.input_quantizers = torch.nn.ModuleList([None])
        self.output_quantizers = torch.nn.ModuleList([None])
        self.param_quantizers = torch.nn.ModuleDict({"weight": None})

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:  # pylint: disable=arguments-differ
        if self.input_quantizers[0]:
            hidden_states = self.input_quantizers[0](hidden_states)

        with self._patch_quantized_parameters():
            ret = super().forward(hidden_states)

        if self.output_quantizers[0]:
            ret = self.output_quantizers[0](ret)

        return ret


try:
    from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHRMSNormGated
except ImportError:
    # Older versions of transformers use Zamba2RMSNormGated in the NemotronH Mamba2 mixer
    pass
else:
    __all__.append("QuantizedNemotronHRMSNormGated")

    map_torch_types_to_onnx[NemotronHRMSNormGated] = ["RMSNormalization"]

    @QuantizationMixin.implements(NemotronHRMSNormGated)
    class QuantizedNemotronHRMSNormGated(QuantizationMixin, NemotronHRMSNormGated):
        """Quantized NemotronH gated grouped RMSNorm, quantized as one op"""

        def __quant_init__(self):
            super().__quant_init__()

            self.input_quantizers = torch.nn.ModuleList([None, None])
            self.output_quantizers = torch.nn.ModuleList([None])
            self.param_quantizers = torch.nn.ModuleDict({"weight": None})

        def forward(self, hidden_states: torch.Tensor, gate=None) -> torch.Tensor:  # pylint: disable=arguments-differ
            if self.input_quantizers[0]:
                hidden_states = self.input_quantizers[0](hidden_states)
            if gate is not None and self.input_quantizers[1]:
                gate = self.input_quantizers[1](gate)

            with self._patch_quantized_parameters():
                ret = super().forward(hidden_states, gate=gate)

            if self.output_quantizers[0]:
                ret = self.output_quantizers[0](ret)

            return ret
