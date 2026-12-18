# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for scripts/all/plan_ad_hoc.py, which plans an ad_hoc run: the
dispatched config, one GPU job per framework."""

import base64
import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(
    0, str(REPO_ROOT / "scripts" / "all")
)  # the planner imports scorecard_ci
_spec = importlib.util.spec_from_file_location(
    "plan_ad_hoc", REPO_ROOT / "scripts" / "all" / "plan_ad_hoc.py"
)
ad_hoc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ad_hoc)


def _b64(text):
    return base64.b64encode(text.encode()).decode()


def test_the_dispatched_config_runs_as_given(monkeypatch, tmp_path):
    text = "# keep me\nmodel:\n  model_id: org/m\n---\nmodel:\n  model_id: org/n\n"
    monkeypatch.setenv("AD_HOC_CONFIG_B64", _b64(text))
    gh = tmp_path / "gh"
    monkeypatch.setenv("GITHUB_OUTPUT", str(gh))

    ad_hoc.main(["--variants", "torch", "--out-dir", str(tmp_path)])

    outputs = dict(line.split("=", 1) for line in gh.read_text().splitlines())
    assert json.loads(outputs["matrix"]) == {
        "include": [{"id": "torch.ad_hoc", "variant": "torch", "item_id": ""}]
    }
    assert (tmp_path / "torch.ad_hoc.yaml").read_text() == text
    assert [i["id"] for i in ad_hoc.plan(_b64(text))] == ["onnx.ad_hoc", "torch.ad_hoc"]


@pytest.mark.parametrize(
    "config_b64, variants, error",
    [
        ("", "both", "needs a base64-encoded config"),
        ("not base64!", "both", "not valid base64"),
        (base64.b64encode(b"\xff\xfe").decode(), "both", "not valid base64 of UTF-8"),
        (_b64("  \n"), "both", "is empty"),
        (_b64("model: {}\n"), "tflite", "variants must be"),
    ],
)
def test_a_bad_ad_hoc_run_fails_the_plan(config_b64, variants, error):
    with pytest.raises(ValueError, match=error):
        ad_hoc.plan(config_b64, variants)
