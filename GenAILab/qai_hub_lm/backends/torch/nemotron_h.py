# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

"""NemotronH model class"""

from GenAILab.bench.yaml_config_parser import YAMLConfigParser
from GenAILab.qai_hub_lm.backends.torch.llm import LLM_Torch
from GenAILab.qai_hub_lm.models.nemotron_h import NemotronHMixin


@YAMLConfigParser.register_model("nemotron_h")
class NemotronH(NemotronHMixin, LLM_Torch):
    pass
