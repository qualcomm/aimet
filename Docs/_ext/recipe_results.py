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

The formatting functions don't need Sphinx, so GenAI Lab tests (and the
recipe collection job) can import this module directly.
"""

import csv
import hashlib
import html
import json
import os
from pathlib import Path

import yaml

CONFIG_URL = "https://github.com/qualcomm/aimet/blob/develop/"
MODEL_URL = "https://huggingface.co/"

PAGES = ("onnx", "torch")
NUMERIC_COLUMNS = ("ppl", "mmlu", "time_min", "cuda_gb", "ram_gb")
COLUMNS = (
    "page",
    "model_id",
    "display_name",
    "config",
    "config_hash",
    *NUMERIC_COLUMNS,
    "aimet_commit",
    "branch",
    "measured_at",
    "gpu",
    "run_url",
)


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
    return any(row.get(c) not in (None, "") for c in ("ppl", "mmlu", "time_min"))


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
    numbers = (
        f"<td>{_number(row['ppl'], 2)}</td><td>{_number(row['mmlu'], 2)}</td>"
        f"<td>{_number(row['time_min'], 0)}</td><td>{_number(row['cuda_gb'], 0)}</td>"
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
    out = [
        '<table class="perf-table">',
        "  <colgroup>",
        '    <col style="width:18%"><col style="width:8%"><col style="width:10%"><col style="width:36%">',
        '    <col style="width:5%"><col style="width:5%"><col style="width:7%"><col style="width:5%"><col style="width:6%">',
        "  </colgroup>",
        "  <thead>",
        "    <tr>",
        "      <th>Model</th><th>Weights</th><th>Acts</th><th>Recipe</th>",
        "      <th>PPL</th><th>MMLU</th><th>Time (min)</th><th>CUDA (GB)</th><th>Config</th>",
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
