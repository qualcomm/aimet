# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

"""Helpers shared by the GenAI scorecard's CI scripts in scripts/all/.

The planners and the recipe results updater import this module for what they'd
otherwise each define: how a ``models`` value names models, the docs tables'
module, the files and matrix a plan hands its jobs, and the GitHub Actions
outputs and job summary.
"""

import importlib.util
import json
import os
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
FRAMEWORKS = ("onnx", "torch")


def frameworks(variants):
    """The frameworks a ``variants`` value selects: both for "both", else that one."""
    if variants == "both":
        return list(FRAMEWORKS)
    if variants in FRAMEWORKS:
        return [variants]
    raise ValueError(f"variants must be 'both', 'onnx' or 'torch', not {variants!r}")


def model_name(model_id):
    """The name ``models`` matches: the last part of model_id, lowercased."""
    return str(model_id).rstrip("/").rsplit("/", 1)[-1].lower()


def select_models(models, available, where):
    """The names a ``models`` value selects: every one of ``available`` for
    "all", else the listed ones, in any case. ``where`` names what holds the
    models, for the error when a listed name isn't one of them."""
    available = set(available)
    if models.strip().lower() == "all":
        return available
    wanted = {name.strip().lower() for name in models.split(",") if name.strip()}
    if not wanted:
        raise ValueError("models is empty; pass 'all' or a list of model names")
    unknown = wanted - available
    if unknown:
        raise ValueError(
            f"models {sorted(unknown)} not found in {where}; "
            f"the models there are {sorted(available)}"
        )
    return wanted


def recipe_results():
    """Docs/_ext/recipe_results.py, with the docs tables' CSV, metric and hash
    helpers. Loaded once, so every script in a process shares one module."""
    module = sys.modules.get("recipe_results")
    if module is None:
        path = REPO_ROOT / "Docs" / "_ext" / "recipe_results.py"
        spec = importlib.util.spec_from_file_location("recipe_results", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules["recipe_results"] = module
        spec.loader.exec_module(module)
    return module


def write_item_configs(items, out_dir):
    """Write each item's config to <out_dir>/<item id>.yaml, the file its job runs:
    its ``text`` as given, or else its one ``doc``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for item in items:
        with open(out_dir / f"{item['id']}.yaml", "w") as f:
            if "text" in item:
                f.write(item["text"])
            else:
                yaml.safe_dump(item["doc"], f, sort_keys=False)


def matrix(items):
    """The job matrix, as JSON: one entry per item, with its id, variant and
    item_id. An item's item_id is its id, unless it set one: "" for the only
    job of its variant, which keeps the per-variant artifact and staging names."""
    return json.dumps(
        {
            "include": [
                {
                    "id": i["id"],
                    "variant": i["variant"],
                    "item_id": i.get("item_id", i["id"]),
                }
                for i in items
            ]
        }
    )


def github_outputs(**values):
    """Append name=value step outputs under GitHub Actions; nothing elsewhere."""
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            for name, value in values.items():
                f.write(f"{name}={value}\n")


def step_summary(text):
    """Append Markdown to the job summary under GitHub Actions; nothing elsewhere."""
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(text + "\n")
