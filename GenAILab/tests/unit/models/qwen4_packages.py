# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

"""Qwen4's transformers packages, for tests parametrized over all of them.

``qwen4_exp`` and ``qwen4_moe`` ship the same model under different class-name
prefixes; the ``qwen4`` fixture in this directory's conftest yields one
:class:`Qwen4Package` per package, skipping those transformers lacks.
"""

import importlib
from dataclasses import dataclass
from types import ModuleType

import pytest

from GenAILab.qai_hub_lm.transforms.qwen4_modeling import _PACKAGES

#: ``transformers.models`` package names, which are also their top-level model types.
PACKAGES = tuple(_PACKAGES)

#: Model types GenAILab registers its Qwen4 adaptations for, by package.
MODEL_TYPES = {
    "qwen4_exp": ("qwen4_exp", "qwen4_exp_text"),
    "qwen4_moe": ("qwen4_moe", "qwen4_moe_text"),
}

#: Every Qwen4 model type, across packages.
ALL_MODEL_TYPES = tuple(t for types in MODEL_TYPES.values() for t in types)


@dataclass(frozen=True)
class Qwen4Package:
    """One package's modeling and configuration modules."""

    name: str
    prefix: str
    modeling: ModuleType
    configuration: ModuleType

    def text(self, suffix: str) -> type:
        """The ``<prefix>Text<suffix>`` modeling class."""
        return getattr(self.modeling, f"{self.prefix}Text{suffix}")

    @property
    def config_cls(self) -> type:
        return getattr(self.configuration, f"{self.prefix}TextConfig")

    @property
    def causal_lm_cls(self) -> type:
        return getattr(self.modeling, f"{self.prefix}ForCausalLM")


def load_package(name: str) -> Qwen4Package:
    """``name``'s modules; skips the calling test when transformers lacks it."""
    import transformers

    modeling = pytest.importorskip(
        f"transformers.models.{name}.modeling_{name}",
        reason=f"transformers {transformers.__version__} has no {name}",
    )
    configuration = importlib.import_module(
        f"transformers.models.{name}.configuration_{name}"
    )
    return Qwen4Package(name, _PACKAGES[name], modeling, configuration)
