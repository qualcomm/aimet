# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

"""Resolve Qwen4's modeling classes across its transformers packages.

transformers ships Qwen4 under two packages whose classes differ only by name
prefix: ``qwen4_exp`` (``Qwen4ExpText*``) and ``qwen4_moe`` (``Qwen4MoeText*``).
Adaptations must patch whichever one the loaded model is built from.
"""

import importlib
import sys
from types import ModuleType

#: ``transformers.models`` package -> class-name prefix.
_PACKAGES = {"qwen4_exp": "Qwen4Exp", "qwen4_moe": "Qwen4Moe"}


def qwen4_modeling_modules() -> list[ModuleType]:
    """The Qwen4 modeling modules available in the installed transformers."""
    modules = []
    for package in _PACKAGES:
        try:
            modules.append(
                importlib.import_module(
                    f"transformers.models.{package}.modeling_{package}"
                )
            )
        except ImportError:
            pass
    return modules


def _prefix(module: ModuleType) -> str:
    return _PACKAGES[module.__name__.rsplit("modeling_", 1)[-1]]


def qwen4_classes(suffix: str) -> tuple[type, ...]:
    """``Qwen4{Exp,Moe}Text<suffix>`` from every available package."""
    return tuple(
        cls
        for module in qwen4_modeling_modules()
        if (cls := getattr(module, f"{_prefix(module)}Text{suffix}", None))
    )


def modeling_of(obj) -> ModuleType:
    """The modeling module ``obj``'s class was defined in."""
    return sys.modules[type(obj).__module__]
