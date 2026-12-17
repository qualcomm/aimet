# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

"""Guard the recipe results CSV that the LLM recipe docs tables are built from.

The tables are rendered by Docs/_ext/recipe_results.py: the numbers come from
Docs/genai_guide/data/llm_recipe_results.csv, and the Weights / Acts / Recipe cells
from each row's config. These tests keep the CSV and the configs in step.
"""

import importlib.util
import math
from collections import Counter
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[4]
RECIPES_DIR = REPO_ROOT / "GenAILab" / "configs" / "recipes"
CSV_PATH = REPO_ROOT / "Docs" / "genai_guide" / "data" / "llm_recipe_results.csv"


def _load_recipe_results():
    spec = importlib.util.spec_from_file_location(
        "recipe_results", REPO_ROOT / "Docs" / "_ext" / "recipe_results.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rr = _load_recipe_results()
ROWS = rr.read_rows(CSV_PATH)
CONFIG_ROWS = [row for row in ROWS if row["config"]]


def _row_id(row):
    return f"{row['page']}-{row['config'] or 'FP32 ' + row['model_id']}"


def test_columns():
    with open(CSV_PATH, newline="") as f:
        header = f.readline().strip().split(",")
    assert tuple(header) == rr.csv_columns(), (
        "The CSV's columns don't match METRICS and RESOURCES in Docs/_ext/recipe_results.py. "
        "Run `python scripts/all/update_recipe_results.py --sync-columns`."
    )


@pytest.mark.parametrize("row", ROWS, ids=_row_id)
def test_row_is_well_formed(row):
    assert row["page"] in rr.PAGES
    assert row["model_id"] and row["display_name"]
    for column in rr.numeric_columns():
        value = row[column]
        if value != "":
            assert math.isfinite(float(value)), f"{column}={value!r} is not a number"
    if not row["config"]:
        assert row["config_hash"] == ""
        assert all(row[c.key] == "" for c in rr.RESOURCES), (
            "FP32 rows report accuracy only"
        )


def test_keys_are_unique():
    keys = Counter((row["page"], row["config"] or row["model_id"]) for row in ROWS)
    assert [key for key, n in keys.items() if n > 1] == []


@pytest.mark.parametrize(
    "recipe",
    sorted(RECIPES_DIR.rglob("*.yaml")),
    ids=lambda p: str(p.relative_to(RECIPES_DIR)),
)
def test_every_recipe_has_a_row(recipe):
    path = str(recipe.relative_to(REPO_ROOT))
    assert any(row["config"] == path for row in ROWS), (
        f"{path} has no row in {CSV_PATH.relative_to(REPO_ROOT)}. "
        "Run recipe collection for it to add its results."
    )


@pytest.mark.parametrize("row", CONFIG_ROWS, ids=_row_id)
def test_config_exists_and_matches_its_hash(row):
    path = REPO_ROOT / row["config"]
    assert path.is_file(), f"{row['config']} no longer exists; remove its row"
    assert row["config_hash"] == rr.config_hash(path), (
        f"{row['config']} changed since its {row['page']} results were measured. "
        "Re-run recipe collection for it to refresh the row."
    )


def test_every_model_has_an_fp32_row_on_its_page():
    for page in rr.PAGES:
        models = {row["model_id"] for row in ROWS if row["page"] == page}
        fp32 = {
            row["model_id"] for row in ROWS if row["page"] == page and not row["config"]
        }
        assert sorted(models - fp32) == [], f"models without an FP32 row on {page}"


def test_model_rows_are_contiguous():
    # The table groups a model's rows under one cell, so they must be adjacent.
    for page in rr.PAGES:
        order = [row["model_id"] for row in ROWS if row["page"] == page]
        groups = [m for i, m in enumerate(order) if i == 0 or order[i - 1] != m]
        assert len(groups) == len(set(groups)), f"a model's rows are split on {page}"


@pytest.mark.parametrize("page", rr.PAGES)
def test_every_page_renders(page):
    table = rr.render_table(ROWS, page)
    shown = [row for row in ROWS if row["page"] == page and rr._is_shown(row)]
    assert table.count("<tr>") == len(shown) + 1  # plus the header row
    for column in (*rr.METRICS, *rr.RESOURCES):
        assert (f"<th>{column.header}</th>" in table) == column.shown
    for row in shown:
        if row["config"]:
            assert rr.CONFIG_URL + row["config"] in table
