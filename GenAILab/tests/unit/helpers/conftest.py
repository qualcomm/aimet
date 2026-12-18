# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

"""Fixtures for the scorecard CI script tests."""

import pytest


@pytest.fixture(autouse=True)
def _outside_github_actions(monkeypatch):
    """Run every test as if outside GitHub Actions.

    The CI scripts write step outputs, the job summary and error annotations
    when these are set, so a test run inside a workflow would otherwise put its
    fake plans and failures on that workflow's run. A test that checks one of
    them sets it again itself.
    """
    for name in ("GITHUB_ACTIONS", "GITHUB_OUTPUT", "GITHUB_STEP_SUMMARY"):
        monkeypatch.delenv(name, raising=False)
