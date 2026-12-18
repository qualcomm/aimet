# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for scripts/all/scorecard_ci.py, the helpers the scorecard's CI scripts share."""

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "all"))

import scorecard_ci  # noqa: E402

AVAILABLE = {"llama-3.2-1b-instruct", "qwen3-1.7b"}


def test_model_name_is_the_last_part_lowercased():
    assert scorecard_ci.model_name("meta-llama/Llama-3.2-1B-Instruct/") == (
        "llama-3.2-1b-instruct"
    )


@pytest.mark.parametrize(
    "models, selected",
    [
        ("all", AVAILABLE),
        (" ALL ", AVAILABLE),
        (" Qwen3-1.7B ,", {"qwen3-1.7b"}),
    ],
)
def test_select_models(models, selected):
    assert scorecard_ci.select_models(models, AVAILABLE, "the suite") == selected


@pytest.mark.parametrize(
    "models, error",
    [
        (" , ", "models is empty"),
        ("qwen3-1.7b, gemma", "models ['gemma'] not found in the suite"),
    ],
)
def test_select_models_rejects(models, error):
    with pytest.raises(ValueError, match=error.replace("[", r"\[").replace("]", r"\]")):
        scorecard_ci.select_models(models, AVAILABLE, "the suite")


def test_recipe_results_is_loaded_once():
    assert scorecard_ci.recipe_results() is scorecard_ci.recipe_results()


def test_plan_files_and_outputs(tmp_path, monkeypatch):
    items = [
        {
            "id": "onnx.model-a.x",
            "variant": "onnx",
            "doc": {"model": {"model_id": "a"}},
        },
        {
            "id": "torch.model-a.x",
            "variant": "torch",
            "doc": {"model": {"model_id": "a"}},
        },
    ]
    scorecard_ci.write_item_configs(items, tmp_path / "plan")
    assert sorted(p.name for p in (tmp_path / "plan").iterdir()) == [
        "onnx.model-a.x.yaml",
        "torch.model-a.x.yaml",
    ]
    assert json.loads(scorecard_ci.matrix(items)) == {
        "include": [
            {"id": "onnx.model-a.x", "variant": "onnx", "item_id": "onnx.model-a.x"},
            {"id": "torch.model-a.x", "variant": "torch", "item_id": "torch.model-a.x"},
        ]
    }
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "out"))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary"))
    scorecard_ci.github_outputs(count=2, changed="true")
    scorecard_ci.step_summary("### Plan")
    assert (tmp_path / "out").read_text() == "count=2\nchanged=true\n"
    assert (tmp_path / "summary").read_text() == "### Plan\n"


def test_frameworks():
    assert scorecard_ci.frameworks("both") == ["onnx", "torch"]
    assert scorecard_ci.frameworks("torch") == ["torch"]
    with pytest.raises(ValueError, match="variants must be"):
        scorecard_ci.frameworks("tflite")
