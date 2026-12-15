# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

"""Shared fixtures for GenAILab model unit tests."""

import pytest

from GenAILab.tests.unit.models.qwen4_packages import PACKAGES, load_package


@pytest.fixture(params=PACKAGES)
def qwen4(request):
    """Each Qwen4 transformers package in turn; skipped where it is missing."""
    return load_package(request.param)
