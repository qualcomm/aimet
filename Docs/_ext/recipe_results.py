# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

"""Render the LLM quantization recipe results tables from a CSV.

The tables on the recipe tutorial pages come from
``Docs/genai_guide/data/llm_recipe_results.csv``, one row per (page, model,
config). The CSV holds the measured numbers; the Weights, Acts and Recipe cells
are rendered from each row's GenAI Lab YAML config, so they always match the
config the row links to.

In a page::

    .. recipe-results:: data/llm_recipe_results.csv
       :page: onnx

The measured columns (accuracy metrics, then recipe cost) are listed once, in
METRICS and RESOURCES below; the CSV's columns, the tables' columns and the
recipe collection job all follow those lists.

The formatting functions don't need Sphinx, so GenAI Lab tests (and the
recipe collection job) can import this module directly.
"""

import csv
import hashlib
import html
import json
import os
from pathlib import Path
from typing import NamedTuple

import yaml

CONFIG_URL = "https://github.com/qualcomm/aimet/blob/develop/"
MODEL_URL = "https://huggingface.co/"

PAGES = ("onnx", "torch")


class Column(NamedTuple):
    """A measured column: its CSV column, table header and display."""

    key: str
    header: str
    decimals: int
    width: str
    # Accuracy metrics: the metric's name in a config's metrics list, which is
    # also its key in the scorecard's accuracy_results
    metric: str = ""
    # False: collected and stored in the CSV, but not shown in the tables yet
    shown: bool = True


# Accuracy metrics, in table order. To add one, add a line here, run
# `python scripts/all/update_recipe_results.py --sync-columns` to add its empty
# CSV column, and add the metric to the recipe configs: their changed hashes
# make the next recipe collection re-measure them. A row whose config doesn't
# list a metric shows "—" for it.
METRICS = (
    Column("ppl", "PPL", 2, "5%", metric="PPL"),
    Column("mmlu", "MMLU", 2, "5%", metric="MMLU"),
)
# Recipe cost, from a recipe row's recipe steps (resources() in
# scripts/all/update_recipe_results.py). FP32 rows have none.
RESOURCES = (
    Column("time_min", "Time (min)", 0, "7%"),
    Column("cuda_gb", "CUDA (GB)", 0, "5%"),
    Column("ram_gb", "RAM (GB)", 0, "5%", shown=False),
)


def numeric_columns():
    """The measured CSV columns: metrics, then recipe cost."""
    return tuple(c.key for c in (*METRICS, *RESOURCES))


def csv_columns():
    """The CSV's columns, in order."""
    return (
        "page",
        "model_id",
        "display_name",
        "config",
        "config_hash",
        *numeric_columns(),
        "aimet_commit",
        "branch",
        "measured_at",
        "gpu",
        "run_url",
    )


def shown_columns():
    """The measured columns the tables show, in order."""
    return [c for c in (*METRICS, *RESOURCES) if c.shown]


def find_repo_root():
    """The repository root, the folder that holds GenAILab/configs/.

    The docs build runs on a copy of Docs/ in the build directory
    (Docs/CMakeLists.txt), so the root isn't simply this file's grandparent.
    AIMET_REPO_ROOT, which the doc target sets, wins; otherwise the nearest
    parent of this file that holds GenAILab/configs/ is used.
    """
    if os.environ.get("AIMET_REPO_ROOT"):
        return Path(os.environ["AIMET_REPO_ROOT"])
    for parent in Path(__file__).resolve().parents:
        if (parent / "GenAILab" / "configs").is_dir():
            return parent
    raise FileNotFoundError(
        f"Can't find the repository root (a folder with GenAILab/configs/) above {__file__}; "
        "set AIMET_REPO_ROOT to it."
    )


def config_hash(path):
    """Hash of a config's parsed content, so comments and formatting don't count."""
    with open(path) as f:
        doc = yaml.safe_load(f)
    return hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()[:16]


def read_rows(csv_path):
    """The CSV's rows as dicts, in file order (which is page order)."""
    with open(csv_path, newline="") as f:
        return list(csv.DictReader(f))


def _upper(value):
    return str(value).upper()


def weights_cell(precision):
    """E.g. "INT4 PCQ" or "INT4 LPBQ"."""
    blocks = precision["blocks"]
    if "qtype" not in blocks:  # blocks keyed by name
        blocks = blocks["default"]
    return f"{_upper(blocks['qtype'])} {blocks.get('granularity', 'PCQ')}"


def acts_cell(precision):
    """E.g. "INT16<br>KV=INT8"."""
    return f"{_upper(precision['activations'])}<br>KV={_upper(precision['kv_cache'])}"


def _step_text(step):
    name = step["name"]
    if name == "SpinQuant":
        rotations = [r for r in ("r1", "r2", "r3") if step.get(f"enable_{r}")]
        return f"SpinQuant ({' + '.join(rotations)})" if rotations else "SpinQuant"
    if name == "AdaScale":
        return f"AdaScale (b={step['num_batches']}, i={step['num_iterations']})"
    return name


def recipe_cell(config):
    """The backbone's techniques before its final Calibration, one per line."""
    recipe = config["recipe"]
    steps = recipe["backbone"] if isinstance(recipe, dict) else recipe
    if isinstance(steps, dict):
        steps = [steps]
    techniques = [_step_text(s) for s in steps if s["name"] != "Calibration"]
    return "<br>".join(techniques) if techniques else "Calibration"


def _number(value, digits):
    if value in (None, ""):
        return "—"
    return f"{float(value):.{digits}f}"


def _is_shown(row):
    """Rows the collection job hasn't measured yet (no numbers at all) are hidden."""
    return any(row.get(c.key) not in (None, "") for c in shown_columns())


def render_row_cells(row, repo_root=None):
    """The cells after the Model cell, as HTML."""
    if row["config"]:
        with open(Path(repo_root or find_repo_root()) / row["config"]) as f:
            config = yaml.safe_load(f)
        precision = config["precision"]
        lead = (
            f"<td>{weights_cell(precision)}</td><td>{acts_cell(precision)}</td>"
            f"<td>{recipe_cell(config)}</td>"
        )
        link = f'<a href="{html.escape(CONFIG_URL + row["config"])}">YAML</a>'
    else:
        lead = "<td>FP32</td><td>FP32</td><td>—</td>"
        link = "—"
    numbers = "".join(
        f"<td>{_number(row.get(c.key), c.decimals)}</td>" for c in shown_columns()
    )
    return f"{lead}\n          {numbers}<td>{link}</td>"


def render_table(rows, page, repo_root=None):
    """The HTML table of one page, with one <tbody> per model."""
    repo_root = repo_root or find_repo_root()
    shown = [r for r in rows if r["page"] == page and _is_shown(r)]
    groups = []
    for row in shown:
        if groups and groups[-1][0]["model_id"] == row["model_id"]:
            groups[-1].append(row)
        else:
            groups.append([row])
    measured = shown_columns()
    widths = "".join(f'<col style="width:{c.width}">' for c in measured)
    headers = "".join(f"<th>{html.escape(c.header)}</th>" for c in measured)
    out = [
        '<table class="perf-table">',
        "  <colgroup>",
        '    <col style="width:18%"><col style="width:8%"><col style="width:10%"><col style="width:36%">',
        f'    {widths}<col style="width:6%">',
        "  </colgroup>",
        "  <thead>",
        "    <tr>",
        "      <th>Model</th><th>Weights</th><th>Acts</th><th>Recipe</th>",
        f"      {headers}<th>Config</th>",
        "    </tr>",
        "  </thead>",
    ]
    for group in groups:
        first = group[0]
        model = (
            f'<td rowspan="{len(group)}"><a href="{html.escape(MODEL_URL + first["model_id"])}">'
            f"{html.escape(first['display_name'])}</a></td>"
        )
        out.append("  <tbody>")
        for i, row in enumerate(group):
            out.append("    <tr>")
            out.append(
                f"      {model if i == 0 else ''}\n      {render_row_cells(row, repo_root)}"
            )
            out.append("    </tr>")
        out.append("  </tbody>")
    out.append("</table>")
    return "\n".join(out)


def setup(app):
    from docutils import nodes
    from docutils.parsers.rst import Directive, directives

    class RecipeResults(Directive):
        """``.. recipe-results:: <csv path relative to the page>`` with ``:page:``."""

        required_arguments = 1
        option_spec = {"page": lambda arg: directives.choice(arg, PAGES)}

        def run(self):
            env = self.state.document.settings.env
            _, csv_path = env.relfn2path(self.arguments[0])
            env.note_dependency(csv_path)
            rows = read_rows(csv_path)
            repo_root = find_repo_root()
            for row in rows:
                if row["config"]:
                    env.note_dependency(str(repo_root / row["config"]))
            page = self.options.get("page", "onnx")
            return [nodes.raw("", render_table(rows, page, repo_root), format="html")]

    app.add_directive("recipe-results", RecipeResults)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
