# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

"""Plan a GenAI scorecard suite run: the regression suites and acceptance.

    python scripts/all/plan_suite_items.py --suite nightly|weekly|acceptance \\
        --out-dir <dir> [--models all|<names>]

- nightly / weekly: one job per config per framework. A suite is a folder of
  configs, one per file: GenAILab/configs/regression/<suite>/<model>/
  <config>.yaml. Every config runs on both frameworks, except one under a folder
  named after a framework (torch/ or onnx/), which runs on that one only. Each
  job is its own process, so a crash or OOM loses only that config, and memory
  peaks don't depend on the configs that ran before it. --models picks models.
- acceptance: one job per framework, running every config in
  GenAILab/configs/acceptance/, joined in sorted path order.

Writes <out-dir>/<item id>.yaml for each item, the config its job runs. Under
GitHub Actions, also writes the outputs count and matrix, and the plan as the
job summary.
"""

import argparse
import sys
from pathlib import Path

import yaml

import scorecard_ci

REPO_ROOT = scorecard_ci.REPO_ROOT
SUITES_DIR = REPO_ROOT / "GenAILab" / "configs" / "regression"
ACCEPTANCE_DIR = REPO_ROOT / "GenAILab" / "configs" / "acceptance"
FRAMEWORKS = scorecard_ci.FRAMEWORKS
SUITES = ("nightly", "weekly", "acceptance")


def _repo_path(path):
    path = Path(path).resolve()
    root = REPO_ROOT.resolve()
    return path.relative_to(root).as_posix() if path.is_relative_to(root) else str(path)


def plan(suite_dir, models="all"):
    """The work items, in a stable order: dicts with id, variant, config, model_id, doc."""
    suite_dir = Path(suite_dir)
    configs = []
    for path in sorted(suite_dir.rglob("*.yaml")):
        with open(path) as f:
            doc = yaml.safe_load(f)
        # <suite>/[onnx|torch/]<model>/<config>.yaml
        only = [p for p in path.relative_to(suite_dir).parts[:-1] if p in FRAMEWORKS]
        configs.append((path, doc, only or list(FRAMEWORKS), path.parent.name))
    if not configs:
        raise ValueError(f"no configs in {suite_dir}")

    wanted = scorecard_ci.select_models(
        models,
        {scorecard_ci.model_name(doc["model"]["model_id"]) for _, doc, _, _ in configs},
        f"the {suite_dir.name} suite",
    )

    items = []
    for path, doc, frameworks, model_folder in configs:
        if scorecard_ci.model_name(doc["model"]["model_id"]) not in wanted:
            continue
        for framework in frameworks:
            items.append(
                {
                    "id": f"{framework}.{model_folder}.{path.stem}",
                    "variant": framework,
                    "config": _repo_path(path),
                    "model_id": doc["model"]["model_id"],
                    "doc": doc,
                }
            )
    ids = [i["id"] for i in items]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise ValueError(f"two configs map to the same job id: {duplicates}")
    return items


def plan_acceptance(acceptance_dir=ACCEPTANCE_DIR):
    """One item per framework, each running every acceptance config."""
    acceptance_dir = Path(acceptance_dir)
    paths = sorted(acceptance_dir.rglob("*.yaml"), key=lambda p: p.as_posix())
    if not paths:
        raise ValueError(f"no configs in {acceptance_dir}")
    docs = []
    for path in paths:
        text = path.read_text()
        docs.append(text if text.endswith("\n") else text + "\n")
    config = f"{_repo_path(acceptance_dir)}/ ({len(paths)} configs)"
    # The only job of its variant, so no item_id (see scorecard_ci.matrix)
    return [
        {
            "item_id": "",
            "id": f"{fw}.acceptance",
            "variant": fw,
            "config": config,
            "text": "---\n".join(docs),
        }
        for fw in FRAMEWORKS
    ]


def plan_suite(suite, models="all", suites_dir=SUITES_DIR):
    """The items for ``suite``; models picks the regression suites' models."""
    if suite != "acceptance":
        return plan(Path(suites_dir) / suite, models)
    if models.strip().lower() != "all":
        raise ValueError("models only applies to the regression suites, not acceptance")
    return plan_acceptance()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--suite", required=True, choices=SUITES)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--models", default="all")
    parser.add_argument("--suites-dir", default=str(SUITES_DIR))
    args = parser.parse_args(argv)

    try:
        items = plan_suite(args.suite, args.models, args.suites_dir)
    except ValueError as e:
        sys.exit(f"Error: {e}")
    scorecard_ci.write_item_configs(items, args.out_dir)

    report = [
        f"### {args.suite} plan ({len(items)} jobs)",
        "",
        f"`models={args.models}`",
        "",
        "| Job | Framework | Config |",
        "|---|---|---|",
    ]
    report += [f"| `{i['id']}` | {i['variant']} | `{i['config']}` |" for i in items]
    text = "\n".join(report)
    print(text)
    scorecard_ci.github_outputs(count=len(items), matrix=scorecard_ci.matrix(items))
    scorecard_ci.step_summary(text)


if __name__ == "__main__":
    main()
