# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the recipe collection scripts: scripts/all/plan_recipe_collection.py
(what a collection run measures) and scripts/all/update_recipe_results.py (how
its results land in the docs tables' CSV). Need only pyyaml."""

import csv
import importlib.util
import json
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(
    0, str(REPO_ROOT / "scripts" / "all")
)  # the scripts import scorecard_ci


def _load(name):
    spec = importlib.util.spec_from_file_location(
        name, REPO_ROOT / "scripts" / "all" / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


plan_mod = _load("plan_recipe_collection")
update_mod = _load("update_recipe_results")
rr = plan_mod.rr

RECIPE = {
    "model": {
        "model_id": "org/Model-A",
        "sequence_length": 2048,
        "context_length": 4096,
    },
    "precision": {
        "activations": "int16",
        "kv_cache": "int8",
        "blocks": {"qtype": "int4", "granularity": "PCQ"},
    },
    "recipe": [
        {"name": "SeqMSE", "dataset": {"name": "Wikitext", "split": "train"}},
        {"name": "Calibration", "dataset": {"name": "Wikitext", "split": "train"}},
    ],
    "metrics": [{"name": "PPL"}, {"name": "MMLU"}],
}


@pytest.fixture
def repo(tmp_path):
    """A repo-shaped tmp dir with recipes for two models."""
    recipes = tmp_path / "GenAILab" / "configs" / "recipes"
    for folder, model_id, stems in (
        ("model-a", "org/Model-A", ("lpbq_seqmse", "pcq_seqmse")),
        ("model-b", "org/Model-B", ("pcq_seqmse",)),
    ):
        (recipes / folder).mkdir(parents=True)
        for stem in stems:
            doc = json.loads(json.dumps(RECIPE))
            doc["model"]["model_id"] = model_id
            (recipes / folder / f"{stem}.yaml").write_text(yaml.safe_dump(doc))
    return tmp_path


def _row(page, model_id, config="", config_hash="", **values):
    row = {c: "" for c in rr.csv_columns()}
    row.update(
        page=page,
        model_id=model_id,
        display_name=model_id.split("/")[-1].replace("-", " "),
        config=config,
        config_hash=config_hash,
        **values,
    )
    return row


def _rel(repo, folder, stem):
    return f"GenAILab/configs/recipes/{folder}/{stem}.yaml"


def _hash(repo, folder, stem):
    return rr.config_hash(repo / _rel(repo, folder, stem))


def _full_rows(repo):
    """Every recipe present and current on both pages, with each model's FP32 row."""
    a1, a2, b1 = (
        ("model-a", "lpbq_seqmse"),
        ("model-a", "pcq_seqmse"),
        ("model-b", "pcq_seqmse"),
    )
    rows = [_row("onnx", "org/Model-A", ppl="10", mmlu="50")]
    rows += [
        _row(
            "onnx",
            "org/Model-A",
            _rel(repo, *a),
            _hash(repo, *a),
            ppl="11",
            mmlu="49",
            time_min="20",
            cuda_gb="30",
        )
        for a in (a1, a2)
    ]
    rows += [
        _row("onnx", "org/Model-B", ppl="12", mmlu="40"),
        _row(
            "onnx",
            "org/Model-B",
            _rel(repo, *b1),
            _hash(repo, *b1),
            ppl="13",
            mmlu="39",
            time_min="5",
            cuda_gb="9",
        ),
    ]
    rows += [
        _row("torch", "org/Model-A", ppl="10", mmlu="50"),
        _row(
            "torch",
            "org/Model-A",
            _rel(repo, *a1),
            _hash(repo, *a1),
            ppl="11",
            mmlu="48",
            time_min="40",
            cuda_gb="20",
        ),
        _row(
            "torch",
            "org/Model-A",
            _rel(repo, *a2),
            _hash(repo, *a2),
            ppl="11",
            mmlu="47",
            time_min="40",
            cuda_gb="20",
        ),
        _row("torch", "org/Model-B", ppl="12", mmlu="40"),
        _row(
            "torch",
            "org/Model-B",
            _rel(repo, *b1),
            _hash(repo, *b1),
            ppl="13",
            mmlu="38",
            time_min="10",
            cuda_gb="9",
        ),
    ]
    return rows


def _plan(repo, rows, models="all", collect="missing", variants="both"):
    return plan_mod.plan(
        repo / "GenAILab/configs/recipes",
        rows,
        models,
        collect,
        variants,
        repo_root=repo,
    )


# ---------------------------------------------------------------------------
# Planner
# ---------------------------------------------------------------------------


def test_nothing_to_collect_when_every_row_is_current(repo):
    assert _plan(repo, _full_rows(repo)) == []


def test_real_csv_is_never_stale():
    """On the committed CSV, a default run only fills rows it doesn't have yet:
    it never re-measures a row that exists, so no committed row is stale."""
    rows = rr.read_rows(plan_mod.CSV_PATH)
    have = {(r["page"], r["config"] or r["model_id"]) for r in rows}
    for item in plan_mod.plan(plan_mod.RECIPES_DIR, rows, "all", "missing", "both"):
        for page in item["pages"]:
            assert (page, item["config"] or item["model_id"]) not in have, item["id"]


def test_stale_hash_is_collected(repo):
    rows = _full_rows(repo)
    rows[1]["config_hash"] = "stale"
    assert [i["id"] for i in _plan(repo, rows)] == ["onnx.model-a.lpbq_seqmse"]


def test_recipe_with_no_row_left_is_collected_as_new(repo):
    """Its only row gone, a recipe targets every variant again, with the FP32
    run its model lacks on the torch page."""
    rows = [
        r
        for r in _full_rows(repo)
        if not r["config"].endswith("model-b/pcq_seqmse.yaml")
    ]
    items = _plan(repo, rows)
    assert [(i["id"], i["pages"]) for i in items] == [
        ("onnx.model-b.pcq_seqmse", ["onnx"]),
        ("torch.model-b.pcq_seqmse", ["torch"]),
    ]


def test_every_recipe_targets_every_page_in_variants(repo):
    """A recipe the CSV shows only on onnx still targets torch: the pages come
    from variants, not from the rows a recipe already has."""
    rows = [
        r
        for r in _full_rows(repo)
        if r["page"] == "onnx" or not r["config"].endswith("model-b/pcq_seqmse.yaml")
    ]
    items = _plan(repo, rows)
    assert [(i["id"], i["pages"]) for i in items] == [
        ("torch.model-b.pcq_seqmse", ["torch"])
    ]
    items = _plan(repo, rows, collect="all")
    recipes = {(i["id"], tuple(i["pages"])) for i in items if i["kind"] == "recipe"}
    assert recipes == {
        (f"{page}.{folder}.{stem}", (page,))
        for page in ("onnx", "torch")
        for folder, stem in (
            ("model-a", "lpbq_seqmse"),
            ("model-a", "pcq_seqmse"),
            ("model-b", "pcq_seqmse"),
        )
    }
    fp32 = {i["id"]: i["pages"] for i in items if i["kind"] == "fp32"}
    assert fp32 == {
        "fp32.model-a": ["onnx", "torch"],
        "fp32.model-b": ["onnx", "torch"],
    }
    assert _plan(repo, rows, variants="onnx") == []  # variants narrows the pages


def test_new_model_targets_every_variant_and_gets_fp32(repo):
    rows = [r for r in _full_rows(repo) if r["model_id"] != "org/Model-B"]
    items = _plan(repo, rows)
    assert [(i["id"], i["variant"], i["pages"]) for i in items] == [
        ("onnx.model-b.pcq_seqmse", "onnx", ["onnx"]),
        ("torch.model-b.pcq_seqmse", "torch", ["torch"]),
        ("fp32.model-b", "onnx", ["onnx", "torch"]),
    ]
    torch_item, fp32_item = items[1], items[2]
    assert (
        torch_item["doc"]["eval_in_onnx"] is True
        and "eval_in_onnx" not in items[0]["doc"]
    )
    assert set(fp32_item["doc"]) == {"model", "metrics"}
    assert [i["metrics"] for i in items] == [["PPL", "MMLU"]] * 3


def test_models_and_variants_filter(repo):
    rows = [r for r in _full_rows(repo) if r["model_id"] != "org/Model-B"]
    items = _plan(repo, rows, models=" MODEL-B ", variants="onnx")
    assert [i["id"] for i in items] == ["onnx.model-b.pcq_seqmse", "fp32.model-b"]
    with pytest.raises(ValueError, match="model-c"):
        _plan(repo, rows, models="model-c")
    with pytest.raises(ValueError, match="collect"):
        _plan(repo, rows, collect="some")


def test_main_writes_configs_plan_and_github_outputs(repo, tmp_path, monkeypatch):
    rows = [r for r in _full_rows(repo) if r["model_id"] != "org/Model-B"]
    csv_path = tmp_path / "results.csv"
    update_mod.write_csv(rows, csv_path)
    out, gh = tmp_path / "plan", tmp_path / "gh_output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(gh))
    monkeypatch.setattr(plan_mod, "REPO_ROOT", repo)
    plan_mod.main(
        [
            "--out-dir",
            str(out),
            "--csv",
            str(csv_path),
            "--recipes-dir",
            str(repo / "GenAILab/configs/recipes"),
        ]
    )
    outputs = dict(line.split("=", 1) for line in gh.read_text().splitlines())
    assert set(outputs) == {"count", "matrix"} and outputs["count"] == "3"
    assert json.loads(outputs["matrix"])["include"][1] == {
        "id": "torch.model-b.pcq_seqmse",
        "variant": "torch",
        "item_id": "torch.model-b.pcq_seqmse",
    }
    assert (
        yaml.safe_load((out / "fp32.model-b.yaml").read_text())["model"]["model_id"]
        == "org/Model-B"
    )
    plan_json = json.loads((out / "plan.json").read_text())
    assert list(plan_json) == ["items"]
    assert [i["id"] for i in plan_json["items"]][2] == "fp32.model-b"
    assert "doc" not in plan_json["items"][0]


# ---------------------------------------------------------------------------
# Updater
# ---------------------------------------------------------------------------


def _q(d):
    """A JSON column as the profiler writes it into profiling_data.csv."""
    return '"' + json.dumps(d).replace('"', '""') + '"'


def _artifact(
    root,
    name,
    ppl=11.5,
    mmlu=48.25,
    minutes=(10.0, 0.5),
    cuda_mb=(20480, 15000),
    ram_mb=(30720, 20000),
    gpu="NVIDIA H100 80GB HBM3",
    visual=None,
    extra=None,
):
    steps = [
        {
            "recipe_name": n,
            "resource_utilization": {
                "elapsed_ms": m * 60000,
                "cuda_peak_mb": c,
                "cpu_peak_mb": r,
            },
        }
        for n, m, c, r in zip(("SeqMSE", "Calibration"), minutes, cuda_mb, ram_mb)
    ]
    components = {"backbone": {"steps": steps}}
    if visual:
        components["visual"] = {
            "steps": [{"recipe_name": "Calibration", "resource_utilization": visual}]
        }
    accuracy = {
        k: {"result": v} for k, v in (("PPL", ppl), ("MMLU", mmlu)) if v is not None
    }
    accuracy.update({k: {"result": v} for k, v in (extra or {}).items()})
    folder = Path(root) / name
    folder.mkdir(parents=True)
    with open(folder / "profiling_data.csv", "w", newline="") as f:
        f.write(
            "model_type,model_id,model_modifiers,precision,components,accuracy_results,export,environment,run_group,analysis\n"
        )
        f.write(
            ",".join(
                [
                    "llm",
                    "org/Model-A",
                    _q({}),
                    _q({}),
                    _q(components),
                    _q(accuracy),
                    "",
                    _q({"gpu_name": gpu}),
                    "rg",
                    "",
                ]
            )
            + "\n"
        )


PROV = {
    "aimet_commit": "abc1234def",
    "branch": "dev/x",
    "run_url": "https://run",
    "measured_at": "2026-11-25",
}


def _items(repo, rows, **kw):
    return [{k: v for k, v in i.items() if k != "doc"} for i in _plan(repo, rows, **kw)]


def test_onnx_recipe_row_updated_with_provenance(repo, tmp_path):
    rows = _full_rows(repo)
    rows[1]["config_hash"] = "stale"
    items = _items(repo, rows)
    _artifact(tmp_path / "art", "test-data-onnx-onnx.model-a.lpbq_seqmse-7")
    m = {i["id"]: update_mod.measure(i, tmp_path / "art", "7") for i in items}
    changes, problems = update_mod.apply(rows, items, m, PROV)
    assert problems == [] and len(changes) == 1
    new = rows[1]
    assert (
        new["ppl"],
        new["mmlu"],
        new["time_min"],
        new["cuda_gb"],
        new["ram_gb"],
    ) == ("11.50", "48.25", "10", "20", "30")
    assert new["config_hash"] == _hash(repo, "model-a", "lpbq_seqmse")
    assert new["gpu"] == "NVIDIA H100 80GB HBM3" and new["aimet_commit"] == "abc1234def"


def test_same_numbers_after_rounding_change_nothing(repo, tmp_path):
    rows = _full_rows(repo)
    items = _items(repo, rows, collect="all", models="model-b", variants="onnx")
    _artifact(
        tmp_path / "art",
        "test-data-onnx-onnx.model-b.pcq_seqmse-7",
        ppl=13.001,
        mmlu=38.999,
        minutes=(4.8, 0.2),
        cuda_mb=(9216, 100),
        ram_mb=(0, 0),
    )
    _artifact(tmp_path / "art", "test-data-onnx-fp32.model-b-7", ppl=12.0, mmlu=40.0)
    rows[4]["ram_gb"] = "0"
    m = {i["id"]: update_mod.measure(i, tmp_path / "art", "7") for i in items}
    for r in rows:
        if r["model_id"] == "org/Model-B" and not r["config"]:
            r.update(ppl="12.00", mmlu="40.00")
        if r["config"].endswith("model-b/pcq_seqmse.yaml"):
            r.update(ppl="13.00", mmlu="39.00", time_min="5", cuda_gb="9")
    before = [dict(r) for r in rows]
    changes, _ = update_mod.apply(rows, items, m, PROV)
    assert changes == [] and rows == before


def test_torch_row_takes_accuracy_from_the_onnx_evaluation(repo, tmp_path):
    rows = _full_rows(repo)
    rows[6]["config_hash"] = "stale"
    items = _items(repo, rows, variants="torch")
    _artifact(
        tmp_path / "art",
        "test-data-torch-torch.model-a.lpbq_seqmse-7",
        ppl=99,
        mmlu=1,
        minutes=(30.0, 1.0),
    )
    _artifact(
        tmp_path / "art",
        "test-data-secondary-torch.model-a.lpbq_seqmse-7",
        ppl=11.25,
        mmlu=47.5,
        minutes=(0.1, 0.1),
    )
    m = {i["id"]: update_mod.measure(i, tmp_path / "art", "7") for i in items}
    update_mod.apply(rows, items, m, PROV)
    assert (rows[6]["ppl"], rows[6]["mmlu"], rows[6]["time_min"]) == (
        "11.25",
        "47.50",
        "31",
    )


def test_fp32_fills_every_page_with_accuracy_only(repo, tmp_path):
    rows = [
        r for r in _full_rows(repo) if r["config"] or r["model_id"] != "org/Model-A"
    ]
    items = [i for i in _items(repo, rows) if i["kind"] == "fp32"]
    _artifact(tmp_path / "art", "test-data-onnx-fp32.model-a-7", ppl=10.5, mmlu=51.0)
    m = {i["id"]: update_mod.measure(i, tmp_path / "art", "7") for i in items}
    update_mod.apply(rows, items, m, PROV)
    fp32 = [r for r in rows if r["model_id"] == "org/Model-A" and not r["config"]]
    assert [(r["page"], r["ppl"], r["time_min"], r["cuda_gb"]) for r in fp32] == [
        ("onnx", "10.50", "", ""),
        ("torch", "10.50", "", ""),
    ]
    for page in ("onnx", "torch"):
        group = [
            r for r in rows if r["page"] == page and r["model_id"] == "org/Model-A"
        ]
        assert not group[0]["config"], "the FP32 row comes first"


def test_new_model_rows_are_appended_together_fp32_first(repo, tmp_path):
    rows = [r for r in _full_rows(repo) if r["model_id"] != "org/Model-B"]
    items = sorted(_items(repo, rows), key=lambda i: i["kind"] != "fp32")
    for i in items:
        _artifact(tmp_path / "art", f"test-data-{i['variant']}-{i['id']}-7")
    _artifact(tmp_path / "art", "test-data-secondary-torch.model-b.pcq_seqmse-7")
    m = {i["id"]: update_mod.measure(i, tmp_path / "art", "7") for i in items}
    changes, problems = update_mod.apply(rows, items, m, PROV)
    assert problems == [] and len(changes) == 4
    order = [
        (r["page"], r["model_id"], Path(r["config"]).stem if r["config"] else "fp32")
        for r in rows
    ]
    for page in ("onnx", "torch"):
        page_rows = [o for o in order if o[0] == page]
        assert page_rows[-2:] == [
            (page, "org/Model-B", "fp32"),
            (page, "org/Model-B", "pcq_seqmse"),
        ]
    assert [r for r in rows if r["model_id"] == "org/Model-B"][0][
        "display_name"
    ] == "Model B"


def test_new_recipe_goes_after_its_models_rows(repo, tmp_path):
    rows = [
        r
        for r in _full_rows(repo)
        if not r["config"].endswith("model-a/pcq_seqmse.yaml")
    ]
    items = _items(repo, rows, variants="onnx")
    assert [i["id"] for i in items] == ["onnx.model-a.pcq_seqmse"]
    _artifact(tmp_path / "art", "test-data-onnx-onnx.model-a.pcq_seqmse-7")
    m = {i["id"]: update_mod.measure(i, tmp_path / "art", "7") for i in items}
    update_mod.apply(rows, items, m, PROV)
    onnx = [
        (r["model_id"], Path(r["config"]).stem if r["config"] else "fp32")
        for r in rows
        if r["page"] == "onnx"
    ]
    assert onnx[:3] == [
        ("org/Model-A", "fp32"),
        ("org/Model-A", "lpbq_seqmse"),
        ("org/Model-A", "pcq_seqmse"),
    ]


@pytest.mark.parametrize(
    "kwargs, reason",
    [
        ({"mmlu": None}, "MMLU is missing"),
        ({"ppl": float("nan")}, "PPL is missing or not finite"),
        ({"cuda_mb": (83000, 100)}, "exceeds"),
    ],
)
def test_bad_results_are_rejected_and_leave_the_row(repo, tmp_path, kwargs, reason):
    rows = _full_rows(repo)
    rows[1]["config_hash"] = "stale"
    items = _items(repo, rows)
    _artifact(tmp_path / "art", "test-data-onnx-onnx.model-a.lpbq_seqmse-7", **kwargs)
    m = {i["id"]: update_mod.measure(i, tmp_path / "art", "7") for i in items}
    before = [dict(r) for r in rows]
    changes, problems = update_mod.apply(rows, items, m, PROV)
    assert changes == [] and rows == before and reason in problems[0][1]


def test_metric_the_config_does_not_list_is_left_empty(repo, tmp_path):
    """A config that evaluates only MMLU gets an empty PPL, not a rejection."""
    rows = _full_rows(repo)
    path = repo / _rel(repo, "model-a", "lpbq_seqmse")
    doc = yaml.safe_load(path.read_text())
    doc["metrics"] = [{"name": "MMLU"}]
    path.write_text(yaml.safe_dump(doc))  # its hash changes, so its row is stale
    items = _items(repo, rows, variants="onnx")
    assert [(i["id"], i["metrics"]) for i in items] == [
        ("onnx.model-a.lpbq_seqmse", ["MMLU"])
    ]
    _artifact(tmp_path / "art", "test-data-onnx-onnx.model-a.lpbq_seqmse-7", ppl=None)
    m = {i["id"]: update_mod.measure(i, tmp_path / "art", "7") for i in items}
    changes, problems = update_mod.apply(rows, items, m, PROV)
    assert problems == [] and len(changes) == 1
    assert (rows[1]["ppl"], rows[1]["mmlu"]) == ("", "48.25")


@pytest.fixture
def grace(monkeypatch):
    """The collector's metric table with Grace added, as one new METRICS line makes it."""
    rr_u = update_mod.rr
    metrics = (*rr_u.METRICS, rr_u.Column("grace", "Grace", 1, "5%", metric="Grace"))
    monkeypatch.setattr(rr_u, "METRICS", metrics)
    return rr_u


def test_a_new_metric_is_one_table_entry(repo, tmp_path, grace):
    """With Grace in METRICS, a config that lists it must report it, the
    collector stores it, and the tables and the summary gain its column."""
    rows = _full_rows(repo)
    rows[1]["config_hash"] = "stale"
    items = _items(repo, rows, variants="onnx")
    items[0]["metrics"] = ["PPL", "MMLU", "Grace"]
    name = "test-data-onnx-onnx.model-a.lpbq_seqmse-7"
    _artifact(tmp_path / "without", name)
    assert update_mod.measure(items[0], tmp_path / "without", "7") == {
        "error": "rejected: Grace is missing or not finite"
    }
    _artifact(tmp_path / "with", name, extra={"Grace": 96.24})
    m = {i["id"]: update_mod.measure(i, tmp_path / "with", "7") for i in items}
    changes, problems = update_mod.apply(rows, items, m, PROV)
    assert problems == [] and rows[1]["grace"] == "96.2"
    table = grace.render_table(rows, "onnx", repo_root=repo)
    assert "<th>MMLU</th><th>Grace</th>" in table and "<td>96.2</td>" in table
    info = {
        "run_id": "7",
        "run_url": "u",
        "branch": "b",
        "commit": "abc1234",
        "gpus": "g",
    }
    summary = update_mod.summary_markdown(changes, problems, items, info)
    assert "| PPL | MMLU | Grace | Time (min) | CUDA (GB) |" in summary


def test_sync_columns_adds_and_drops_metric_columns(tmp_path, grace, monkeypatch):
    csv_path = tmp_path / "results.csv"
    before = [c for c in grace.csv_columns() if c != "grace"]
    with open(csv_path, "w", newline="") as f:  # the CSV before Grace was added
        writer = csv.DictWriter(
            f, fieldnames=before, lineterminator="\n", extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerow(_row("onnx", "org/Model-A", ppl="10", mmlu="50"))
    update_mod.main(["--sync-columns", "--csv", str(csv_path)])
    rows = grace.read_rows(csv_path)
    assert list(rows[0]) == list(grace.csv_columns())
    assert (rows[0]["ppl"], rows[0]["mmlu"], rows[0]["grace"]) == ("10", "50", "")
    monkeypatch.setattr(grace, "METRICS", grace.METRICS[1:])  # retire PPL
    update_mod.main(["--sync-columns", "--csv", str(csv_path)])
    rows = grace.read_rows(csv_path)
    assert "ppl" not in rows[0] and rows[0]["mmlu"] == "50"
    with pytest.raises(SystemExit):  # a collection needs its arguments
        update_mod.main(["--csv", str(csv_path)])


def test_missing_job_results_are_reported(repo, tmp_path):
    rows = _full_rows(repo)
    rows[6]["config_hash"] = "stale"
    items = _items(repo, rows, variants="torch")
    (tmp_path / "art").mkdir()
    _artifact(tmp_path / "art", "test-data-torch-torch.model-a.lpbq_seqmse-7")
    m = {i["id"]: update_mod.measure(i, tmp_path / "art", "7") for i in items}
    assert "ONNX evaluation" in m["torch.model-a.lpbq_seqmse"]["error"]


def test_resources_cover_every_component():
    comps = {
        "backbone": {
            "steps": [
                {
                    "resource_utilization": {
                        "elapsed_ms": 60000,
                        "cuda_peak_mb": 1024,
                        "cpu_peak_mb": 2048,
                    }
                }
            ]
        },
        "visual": {
            "steps": [
                {
                    "resource_utilization": {
                        "elapsed_ms": 120000,
                        "cuda_peak_mb": 4096,
                        "cpu_peak_mb": 1024,
                    }
                }
            ]
        },
    }
    assert update_mod.resources(comps) == (3.0, 4.0, 2.0)
    assert (
        update_mod.gpu_memory_gb("NVIDIA H200 141GB") == 141
        and update_mod.gpu_memory_gb("Some GPU") is None
    )


def _main_args(tmp_path, plan_path, csv_path):
    return [
        "--plan",
        str(plan_path),
        "--artifacts",
        str(tmp_path / "art"),
        "--run-id",
        "7",
        "--run-url",
        "https://run",
        "--commit",
        "abc1234",
        "--branch",
        "dev/x",
        "--head",
        "def5678",
        "--summary",
        str(tmp_path / "summary.md"),
        "--csv",
        str(csv_path),
    ]


def _outputs(path):
    return dict(line.split("=", 1) for line in path.read_text().splitlines())


def test_main_end_to_end(repo, tmp_path, monkeypatch):
    rows = _full_rows(repo)
    rows[1]["config_hash"] = "stale"
    csv_path = tmp_path / "results.csv"
    update_mod.write_csv(rows, csv_path)
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps({"items": _items(repo, rows)}))
    _artifact(tmp_path / "art", "test-data-onnx-onnx.model-a.lpbq_seqmse-7")
    gh = tmp_path / "gh"
    monkeypatch.setenv("GITHUB_OUTPUT", str(gh))
    update_mod.main(_main_args(tmp_path, plan_path, csv_path))
    assert _outputs(gh) == {"changed": "true", "failed": "0"}
    summary = (tmp_path / "summary.md").read_text()
    assert "11 → 11.50" in summary and "has moved" in summary
    with open(csv_path, newline="") as f:
        reread = list(csv.DictReader(f))
    assert list(reread[0]) == list(rr.csv_columns()) and reread[1]["mmlu"] == "48.25"


def test_main_counts_failures_and_lists_them_first(repo, tmp_path, monkeypatch):
    rows = _full_rows(repo)
    rows[1]["config_hash"] = "stale"
    csv_path = tmp_path / "results.csv"
    update_mod.write_csv(rows, csv_path)
    before = csv_path.read_text()
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps({"items": _items(repo, rows)}))
    _artifact(
        tmp_path / "art", "test-data-onnx-onnx.model-a.lpbq_seqmse-7", ppl=float("nan")
    )
    gh = tmp_path / "gh"
    monkeypatch.setenv("GITHUB_OUTPUT", str(gh))
    update_mod.main(_main_args(tmp_path, plan_path, csv_path))
    assert _outputs(gh) == {"changed": "false", "failed": "1"}
    assert csv_path.read_text() == before
    summary = (tmp_path / "summary.md").read_text()
    assert summary.index("onnx.model-a.lpbq_seqmse") < summary.index("No row changed")
