# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

"""Plan a GenAI scorecard recipe_collection run: what to measure, one job each.

    python scripts/all/plan_recipe_collection.py --out-dir <dir> \\
        [--models all|<names>] [--collect missing|all] [--variants both|onnx|torch]

Every recipe in GenAILab/configs/recipes/ targets every docs page in
--variants (the CSV's page column): "onnx" is quantized and evaluated in
aimet-onnx; "torch" is quantized in aimet-torch and evaluated in aimet-onnx.
Which pages a recipe already has rows on doesn't matter.

A work item is one config on one framework:

- recipe items: with --collect missing, a target page whose row is missing or
  was measured on another version of the config (its config_hash differs);
  with --collect all, every target page.
- FP32 items, added automatically: one ONNX run per selected model that has a
  target page with no FP32 row (or every such model, with --collect all). The
  config is one of the model's recipes without its precision and recipe; both
  pages' FP32 rows come from it, since the torch page's FP32 baseline is
  evaluated in aimet-onnx.

Writes <out-dir>/<item id>.yaml for each item, the config its job runs, and
<out-dir>/plan.json, the items for scripts/all/update_recipe_results.py. Under
GitHub Actions, also writes the outputs count and matrix, and the plan as the
job summary.
"""

import argparse
import json
import sys
from pathlib import Path

import yaml

import scorecard_ci

REPO_ROOT = scorecard_ci.REPO_ROOT
RECIPES_DIR = REPO_ROOT / "GenAILab" / "configs" / "recipes"
CSV_PATH = REPO_ROOT / "Docs" / "genai_guide" / "data" / "llm_recipe_results.csv"

rr = scorecard_ci.recipe_results()


def fp32_config(doc):
    """A recipe config without its precision and recipe: the model's FP32 baseline."""
    return {k: v for k, v in doc.items() if k not in ("precision", "recipe")}


def config_metrics(doc):
    """The names of the metrics a config evaluates, which its results must have."""
    return [m["name"] for m in doc.get("metrics") or []]


def plan(recipes_dir, rows, models, collect, variants, repo_root=REPO_ROOT):
    """The work items, in a stable order. Each is a dict with id, kind, variant,
    pages, config (recipe items), model_id, metrics (the names its config
    evaluates) and doc (the config to run)."""
    if collect not in ("missing", "all"):
        raise ValueError(f"collect must be 'missing' or 'all', not {collect!r}")
    pages = {"both": ["onnx", "torch"], "onnx": ["onnx"], "torch": ["torch"]}.get(
        variants
    )
    if pages is None:
        raise ValueError(
            f"variants must be 'both', 'onnx' or 'torch', not {variants!r}"
        )

    recipes = []
    for path in sorted(Path(recipes_dir).rglob("*.yaml")):
        with open(path) as f:
            doc = yaml.safe_load(f)
        rel = path.resolve().relative_to(Path(repo_root).resolve()).as_posix()
        recipes.append((path, rel, doc))
    selected = scorecard_ci.select_models(
        models,
        {scorecard_ci.model_name(d["model"]["model_id"]) for _, _, d in recipes},
        "the recipes",
    )

    by_config = {(r["page"], r["config"]): r for r in rows if r["config"]}
    fp32_rows = {(r["page"], r["model_id"]) for r in rows if not r["config"]}

    items, fp32_needed = [], {}
    for path, rel, doc in recipes:
        model_id = doc["model"]["model_id"]
        if scorecard_ci.model_name(model_id) not in selected:
            continue
        current_hash = rr.config_hash(path)
        for page in pages:
            row = by_config.get((page, rel))
            if collect == "all" or row is None or row["config_hash"] != current_hash:
                run_doc = dict(doc)
                if page == "torch":
                    # Quantize in torch, evaluate the export in aimet-onnx
                    run_doc["eval_in_onnx"] = True
                items.append(
                    {
                        "id": f"{page}.{path.parent.name}.{path.stem}",
                        "kind": "recipe",
                        "variant": page,
                        "pages": [page],
                        "config": rel,
                        "config_hash": current_hash,
                        "model_id": model_id,
                        "metrics": config_metrics(run_doc),
                        "doc": run_doc,
                    }
                )
            # FP32 rows are needed on every page the model is shown on
            if collect == "all" or (page, model_id) not in fp32_rows:
                entry = fp32_needed.setdefault(
                    model_id,
                    {"pages": [], "doc": fp32_config(doc), "folder": path.parent.name},
                )
                if page not in entry["pages"]:
                    entry["pages"].append(page)

    for model_id, entry in sorted(fp32_needed.items()):
        items.append(
            {
                "id": f"fp32.{entry['folder']}",
                "kind": "fp32",
                "variant": "onnx",
                "pages": sorted(entry["pages"]),
                "config": "",
                "config_hash": "",
                "model_id": model_id,
                "metrics": config_metrics(entry["doc"]),
                "doc": entry["doc"],
            }
        )
    return items


def write_plan(items, out_dir):
    """Write each item's config, and plan.json with the items for the updater."""
    scorecard_ci.write_item_configs(items, out_dir)
    plan_items = [{k: v for k, v in i.items() if k != "doc"} for i in items]
    with open(Path(out_dir) / "plan.json", "w") as f:
        json.dump({"items": plan_items}, f, indent=2)


def _markdown(items, collect, models, variants):
    lines = [
        f"### Recipe collection plan ({len(items)} jobs)",
        "",
        f"`models={models}` · `collect={collect}` · `variants={variants}`",
        "",
    ]
    if not items:
        return "\n".join(
            lines
            + ["Nothing to collect: every selected row is present and up to date."]
        )
    lines += ["| Job | Framework | Fills |", "|---|---|---|"]
    lines += [
        f"| `{i['id']}` | {i['variant']} | {', '.join(i['pages'])} |" for i in items
    ]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--models", default="all")
    parser.add_argument("--collect", default="missing")
    parser.add_argument("--variants", default="both")
    parser.add_argument("--recipes-dir", default=str(RECIPES_DIR))
    parser.add_argument("--csv", default=str(CSV_PATH))
    args = parser.parse_args(argv)

    rows = rr.read_rows(args.csv)
    try:
        items = plan(
            args.recipes_dir,
            rows,
            args.models,
            args.collect,
            args.variants,
            repo_root=REPO_ROOT,
        )
    except ValueError as e:
        sys.exit(f"Error: {e}")
    write_plan(items, args.out_dir)
    report = _markdown(items, args.collect, args.models, args.variants)
    print(report)
    scorecard_ci.github_outputs(count=len(items), matrix=scorecard_ci.matrix(items))
    scorecard_ci.step_summary(report)


if __name__ == "__main__":
    main()
