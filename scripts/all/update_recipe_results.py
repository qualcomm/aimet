# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

"""Write a recipe_collection run's results into the docs tables' CSV.

    python scripts/all/update_recipe_results.py --plan <plan.json> --artifacts <dir> \\
        --run-id <id> --run-url <url> --commit <sha> --branch <name> --summary <out.md>
    python scripts/all/update_recipe_results.py --sync-columns [--csv <csv>]

<dir> holds the run's downloaded result artifacts, one folder each:
test-data-<variant>-<item>-<run id> for every job, and
test-data-secondary-<item>-<run id> for the torch jobs' ONNX evaluation.

For each item of the plan (scripts/all/plan_recipe_collection.py):
- onnx recipe item: its metrics, Time, CUDA and RAM from its row;
- torch recipe item: Time, CUDA and RAM from the torch row, its metrics from
  the secondary ONNX row (the torch page's numbers are evaluated in aimet-onnx);
- fp32 item: its metrics only, written to the FP32 row of each page it fills.

The metrics are the ones in METRICS (Docs/_ext/recipe_results.py). Time is the
recipe steps' elapsed time over every component, CUDA and RAM the highest step
peak. An item is written only if it passes the sanity checks: every metric its
config lists present and finite, and the CUDA peak within the GPU's memory. A
metric its config doesn't list is left empty. An item that fails a check, or
whose job failed, leaves its whole row unchanged and counts as failed. Rows are
keyed on (page, config), FP32 rows on (page, model_id). A new recipe goes after
its model's last row on the page; a new model goes at the end of the page, FP32
row first.

Writes the Markdown summary for the PR body, failures first, and, under GitHub
Actions, the outputs changed=true|false and failed=<count> and an error
annotation for each failed item.

--sync-columns rewrites the CSV with the columns of METRICS and RESOURCES,
keeping every value: run it after adding or removing a metric.
"""

import argparse
import csv
import datetime
import json
import math
import os
import re
import sys
from pathlib import Path

import scorecard_ci

CSV_PATH = (
    scorecard_ci.REPO_ROOT / "Docs" / "genai_guide" / "data" / "llm_recipe_results.csv"
)

rr = scorecard_ci.recipe_results()

# GPU memory in GB by the name torch reports, for the CUDA sanity check. A name
# with "<n>GB" in it is read from the name.
GPU_MEMORY_GB = {
    "NVIDIA H100 80GB HBM3": 80,
    "NVIDIA A100-SXM4-80GB": 80,
    "NVIDIA A100-SXM4-40GB": 40,
}


# ---------------------------------------------------------------------------
# Results rows
# ---------------------------------------------------------------------------


def _json_field(value):
    """A JSON column of profiling_data.csv, as the ingest Lambda reads it."""
    if not value:
        return {}
    return json.loads(value.strip().strip('"').replace('""', '"'))


def read_results(csv_path):
    """profiling_data.csv rows with their JSON columns parsed."""
    csv.field_size_limit(sys.maxsize)
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for column in (
            "model_modifiers",
            "precision",
            "components",
            "accuracy_results",
            "environment",
        ):
            row[column] = _json_field(row.get(column, ""))
    return rows


def resources(components):
    """(recipe minutes, CUDA peak GB, RAM peak GB) over every component's recipe steps."""
    steps = [s for c in components.values() for s in c.get("steps", [])]
    if not steps:
        return None, None, None
    ru = [s.get("resource_utilization", {}) for s in steps]
    minutes = sum(r.get("elapsed_ms", 0) for r in ru) / 60000
    return (
        minutes,
        max(r.get("cuda_peak_mb", 0) for r in ru) / 1024,
        max(r.get("cpu_peak_mb", 0) for r in ru) / 1024,
    )


def metric(row, name):
    value = (row["accuracy_results"].get(name) or {}).get("result")
    return float(value) if isinstance(value, (int, float)) else None


def gpu_memory_gb(gpu_name):
    if gpu_name in GPU_MEMORY_GB:
        return GPU_MEMORY_GB[gpu_name]
    match = re.search(r"(\d+)\s*GB", gpu_name or "")
    return int(match[1]) if match else None


# ---------------------------------------------------------------------------
# One item's measurement
# ---------------------------------------------------------------------------


def _one_row(artifacts, name):
    """The single results row of artifact folder ``name``, or an error string."""
    folders = [p for p in Path(artifacts).iterdir() if p.is_dir() and p.name == name]
    if not folders or not (folders[0] / "profiling_data.csv").exists():
        return None, f"no results ({name} is missing: the job failed or didn't run)"
    rows = read_results(folders[0] / "profiling_data.csv")
    if len(rows) != 1:
        return None, f"expected 1 results row in {name}, found {len(rows)}"
    return rows[0], None


def measure(item, artifacts, run_id):
    """{"values": {...}, "gpu": ...} for the item, or {"error": ...}."""
    row, error = _one_row(
        artifacts, f"test-data-{item['variant']}-{item['id']}-{run_id}"
    )
    if error:
        return {"error": error}
    accuracy_row = row
    if item["kind"] == "recipe" and item["variant"] == "torch":
        accuracy_row, error = _one_row(
            artifacts, f"test-data-secondary-{item['id']}-{run_id}"
        )
        if error:
            return {"error": f"ONNX evaluation: {error}"}
    values = {c.key: metric(accuracy_row, c.metric) for c in rr.METRICS}
    values.update({c.key: None for c in rr.RESOURCES})
    if item["kind"] == "recipe":
        values["time_min"], values["cuda_gb"], values["ram_gb"] = resources(
            row["components"]
        )
    gpu = row["environment"].get("gpu_name", "")

    listed = set(item["metrics"])
    for c in rr.METRICS:
        value = values[c.key]
        if value is None or not math.isfinite(value):
            if c.metric in listed:
                return {"error": f"rejected: {c.metric} is missing or not finite"}
            values[c.key] = None  # not asked for: left empty
    if item["kind"] == "recipe" and values["time_min"] is None:
        return {"error": "rejected: the results row has no recipe steps"}
    limit = gpu_memory_gb(gpu)
    if (
        values["cuda_gb"] is not None
        and limit is not None
        and values["cuda_gb"] > limit
    ):
        return {
            "error": f"rejected: CUDA peak {values['cuda_gb']:.1f} GB exceeds the {gpu}'s {limit} GB"
        }
    return {"values": values, "gpu": gpu, "gpu_checked": limit is not None}


# ---------------------------------------------------------------------------
# Writing rows
# ---------------------------------------------------------------------------


def _stored(values):
    """Each number as the CSV stores it, which is how the page shows it."""
    decimals = {c.key: c.decimals for c in (*rr.METRICS, *rr.RESOURCES)}
    return {k: ("" if v is None else f"{v:.{decimals[k]}f}") for k, v in values.items()}


def _display_name(rows, model_id):
    for r in rows:
        if r["model_id"] == model_id and r["display_name"]:
            return r["display_name"]
    return model_id.rsplit("/", 1)[-1].replace("-", " ")


def _insert_at(rows, page, model_id):
    """Index for a new row: after the model's last row on the page, or at the end
    of the page's rows when the model is new to it."""
    last_model = last_page = None
    for i, r in enumerate(rows):
        if r["page"] == page:
            last_page = i
            if r["model_id"] == model_id:
                last_model = i
    if last_model is not None:
        return last_model + 1
    return (last_page + 1) if last_page is not None else len(rows)


def apply(rows, plan_items, measurements, provenance):
    """Update ``rows`` in place. Returns (changes, problems): changes are
    (page, model_id, config, old row or None, new row) tuples."""
    changes, problems = [], []
    for item in plan_items:
        m = measurements[item["id"]]
        if "error" in m:
            problems.append((item, m["error"]))
            continue
        stored = _stored(m["values"])
        for page in item["pages"]:
            if item["kind"] == "fp32":
                key = (
                    lambda r: r["page"] == page
                    and not r["config"]
                    and r["model_id"] == item["model_id"]
                )
                stored_page = {**stored, **{c.key: "" for c in rr.RESOURCES}}
            else:
                key = lambda r: r["page"] == page and r["config"] == item["config"]
                stored_page = stored
            index = next((i for i, r in enumerate(rows) if key(r)), None)
            old = dict(rows[index]) if index is not None else None
            new = dict(old) if old else {c: "" for c in rr.csv_columns()}
            new.update(
                {
                    "page": page,
                    "model_id": item["model_id"],
                    "config": item["config"],
                    "config_hash": item["config_hash"],
                    **stored_page,
                }
            )
            new["display_name"] = new["display_name"] or _display_name(
                rows, item["model_id"]
            )
            if old is not None and all(
                old.get(c, "") == new[c] for c in ("config_hash", *rr.numeric_columns())
            ):
                continue  # no change after rounding; keep the old provenance too
            new.update(provenance, gpu=m["gpu"])
            if index is not None:
                rows[index] = new
            else:
                rows.insert(_insert_at(rows, page, item["model_id"]), new)
            changes.append((page, item["model_id"], item["config"], old, new))
    _fp32_first(rows)
    return changes, problems


def _fp32_first(rows):
    """Within each page, keep each model's FP32 row first and its rows together."""
    out = []
    for page in dict.fromkeys(r["page"] for r in rows):
        page_rows = [r for r in rows if r["page"] == page]
        for model_id in dict.fromkeys(r["model_id"] for r in page_rows):
            group = [r for r in page_rows if r["model_id"] == model_id]
            out += [r for r in group if not r["config"]] + [
                r for r in group if r["config"]
            ]
    rows[:] = out


def write_csv(rows, csv_path):
    with open(csv_path, "w", newline="") as f:
        columns = rr.csv_columns()
        writer = csv.DictWriter(f, fieldnames=list(columns), lineterminator="\n")
        writer.writeheader()
        writer.writerows({c: r.get(c, "") for c in columns} for r in rows)


def summary_markdown(changes, problems, plan_items, info):
    lines = [
        f"Results of recipe collection run [{info['run_id']}]({info['run_url']}) on `{info['branch']}`, "
        f"measured at `{info['commit'][:7]}` on {info['gpus'] or 'unknown GPU'}.",
        "",
    ]
    if info.get("moved"):
        lines += [
            f"Note: `{info['branch']}` has moved since the measured commit; these numbers are for "
            f"`{info['commit'][:7]}`, not for the branch's current head.",
            "",
        ]
    if problems:
        lines += [f"**{len(problems)} failed**, their rows unchanged:", ""]
        lines += [f"- `{item['id']}`: {reason}" for item, reason in problems]
        lines.append("")
    if changes:
        shown = rr.shown_columns()
        lines += [
            "| Page | Model | Config | " + " | ".join(c.header for c in shown) + " |",
            "|---|---|---|" + "---|" * len(shown),
        ]
        for page, model_id, config, old, new in changes:

            def cell(c):
                before = old.get(c, "") if old else ""
                return (
                    (new[c] or "—")
                    if before == new[c]
                    else f"{before or '—'} → {new[c] or '—'}"
                )

            name = Path(config).name if config else "FP32"
            lines.append(
                f"| {page} | {model_id} | {name} | "
                + " | ".join(cell(c.key) for c in shown)
                + " |"
            )
        lines.append("")
    else:
        lines += ["No row changed after rounding.", ""]
    if info.get("unchecked_gpus"):
        lines += [
            f"The CUDA check was skipped for {', '.join(info['unchecked_gpus'])}: its memory isn't known.",
            "",
        ]
    lines.append(
        f"{len(plan_items)} jobs planned, {len(changes)} rows changed, {len(problems)} failed."
    )
    return "\n".join(lines)


def _annotation(item_id, reason):
    """A failed item for a GitHub error annotation, which can't hold raw newlines."""
    text = f"{item_id}: {reason}"
    return text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--plan")
    parser.add_argument("--artifacts")
    parser.add_argument("--run-id")
    parser.add_argument("--run-url")
    parser.add_argument("--commit")
    parser.add_argument("--branch")
    parser.add_argument(
        "--head", default="", help="The branch's current head, to note if it moved"
    )
    parser.add_argument("--summary")
    parser.add_argument("--csv", default=str(CSV_PATH))
    parser.add_argument(
        "--sync-columns",
        action="store_true",
        help="Only rewrite the CSV with the current columns, keeping every value",
    )
    args = parser.parse_args(argv)

    if args.sync_columns:
        write_csv(rr.read_rows(args.csv), args.csv)
        print(f"Wrote {args.csv} with columns {', '.join(rr.csv_columns())}")
        return
    required = ("plan", "artifacts", "run_id", "run_url", "commit", "branch", "summary")
    missing = [f"--{a.replace('_', '-')}" for a in required if getattr(args, a) is None]
    if missing:
        parser.error(f"the following arguments are required: {', '.join(missing)}")

    with open(args.plan) as f:
        items = json.load(f)["items"]
    rows = rr.read_rows(args.csv)
    measurements = {
        item["id"]: measure(item, args.artifacts, args.run_id) for item in items
    }
    provenance = {
        "aimet_commit": args.commit,
        "branch": args.branch,
        "run_url": args.run_url,
        "measured_at": datetime.datetime.now(datetime.timezone.utc).strftime(
            "%Y-%m-%d"
        ),
    }
    # FP32 items first, so a new model's FP32 row exists before its recipes'
    ordered = sorted(items, key=lambda i: i["kind"] != "fp32")
    changes, problems = apply(rows, ordered, measurements, provenance)
    if changes:
        write_csv(rows, args.csv)

    good = [m for m in measurements.values() if "values" in m]
    info = {
        "run_id": args.run_id,
        "run_url": args.run_url,
        "branch": args.branch,
        "commit": args.commit,
        "moved": bool(args.head) and args.head != args.commit,
        "gpus": ", ".join(sorted({m["gpu"] for m in good if m["gpu"]})),
        "unchecked_gpus": sorted(
            {m["gpu"] or "an unnamed GPU" for m in good if not m["gpu_checked"]}
        ),
    }
    text = summary_markdown(changes, problems, items, info)
    Path(args.summary).write_text(text + "\n")
    print(text)
    if os.environ.get("GITHUB_ACTIONS") == "true":
        for item, reason in problems:
            print(
                f"::error title=Recipe collection failed::{_annotation(item['id'], reason)}"
            )
    scorecard_ci.github_outputs(
        changed="true" if changes else "false", failed=len(problems)
    )


if __name__ == "__main__":
    main()
