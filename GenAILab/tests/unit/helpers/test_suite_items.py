# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for scripts/all/plan_suite_items.py, which plans a suite run's GPU jobs:
one per config per framework for the regression suites, one per framework for
acceptance. Need only pyyaml."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(
    0, str(REPO_ROOT / "scripts" / "all")
)  # the planner imports scorecard_ci
_spec = importlib.util.spec_from_file_location(
    "plan_suite_items", REPO_ROOT / "scripts" / "all" / "plan_suite_items.py"
)
suite = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(suite)


def _write(root, rel, model_id):
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(
            {
                "model": {
                    "model_id": model_id,
                    "sequence_length": 2048,
                    "context_length": 4096,
                },
                "metrics": [{"name": "PPL"}],
            }
        )
    )


@pytest.fixture
def nightly(tmp_path):
    root = tmp_path / "nightly"
    _write(root, "model-a/fp32.yaml", "org/Model-A")
    _write(root, "model-a/pcq_calibration.yaml", "org/Model-A")
    _write(root, "onnx/model-b/analysis.yaml", "org/Model-B")
    return root


def test_every_config_runs_on_both_frameworks_unless_in_a_framework_folder(nightly):
    items = suite.plan(nightly)
    assert [(i["id"], i["variant"]) for i in items] == [
        ("onnx.model-a.fp32", "onnx"),
        ("torch.model-a.fp32", "torch"),
        ("onnx.model-a.pcq_calibration", "onnx"),
        ("torch.model-a.pcq_calibration", "torch"),
        ("onnx.model-b.analysis", "onnx"),
    ]
    assert items[0]["doc"]["model"]["model_id"] == "org/Model-A"


def test_models_filter(nightly):
    assert [i["id"] for i in suite.plan(nightly, " MODEL-B ")] == [
        "onnx.model-b.analysis"
    ]
    with pytest.raises(ValueError, match="model-c"):
        suite.plan(nightly, "model-c")
    with pytest.raises(ValueError, match="empty"):
        suite.plan(nightly, ", ")


def test_two_configs_with_one_job_id_are_rejected(nightly):
    _write(nightly, "onnx/model-a/fp32.yaml", "org/Model-A")
    with pytest.raises(ValueError, match="onnx.model-a.fp32"):
        suite.plan(nightly)


def test_main_writes_configs_and_github_outputs(nightly, tmp_path, monkeypatch):
    gh = tmp_path / "gh"
    monkeypatch.setenv("GITHUB_OUTPUT", str(gh))
    suite.main(
        [
            "--suite",
            "nightly",
            "--suites-dir",
            str(nightly.parent),
            "--out-dir",
            str(tmp_path / "out"),
        ]
    )
    outputs = dict(line.split("=", 1) for line in gh.read_text().splitlines())
    assert set(outputs) == {"count", "matrix"} and outputs["count"] == "5"
    assert json.loads(outputs["matrix"])["include"][4] == {
        "id": "onnx.model-b.analysis",
        "variant": "onnx",
        "item_id": "onnx.model-b.analysis",
    }
    assert (tmp_path / "out" / "torch.model-a.fp32.yaml").exists()
    assert not (tmp_path / "out" / "plan.json").exists()


@pytest.mark.parametrize("name", ["nightly", "weekly"])
def test_real_suites_plan_one_job_per_config_and_framework(name):
    files = sorted((suite.SUITES_DIR / name).rglob("*.yaml"))
    items = suite.plan(suite.SUITES_DIR / name)
    only_one = [
        f
        for f in files
        if set(f.relative_to(suite.SUITES_DIR / name).parts[:-1])
        & set(suite.FRAMEWORKS)
    ]
    assert files and len(items) == 2 * len(files) - len(only_one)
    assert all(
        i["config"].startswith(f"GenAILab/configs/regression/{name}/") for i in items
    )


def test_acceptance_is_one_job_per_framework_running_every_config():
    items = suite.plan_suite("acceptance")
    assert [(i["id"], i["variant"]) for i in items] == [
        ("onnx.acceptance", "onnx"),
        ("torch.acceptance", "torch"),
    ]
    files = sorted(suite.ACCEPTANCE_DIR.rglob("*.yaml"), key=lambda p: p.as_posix())
    docs = list(yaml.safe_load_all(items[0]["text"]))
    assert docs == [yaml.safe_load(f.read_text()) for f in files]
    assert items[0]["text"] == items[1]["text"]
    # The only job of each variant, so its artifact keeps the per-variant name
    assert {
        e["item_id"] for e in json.loads(suite.scorecard_ci.matrix(items))["include"]
    } == {""}


def test_models_only_applies_to_the_regression_suites():
    with pytest.raises(ValueError, match="only applies to the regression"):
        suite.plan_suite("acceptance", models="qwen3-0.6b")
