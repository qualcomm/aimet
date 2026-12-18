# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the ingest Lambda's database writes."""

import csv
import importlib.util
import io
import json
import sys
import types
from pathlib import Path

import pytest

LAMBDA_PATH = (
    Path(__file__).resolve().parents[3]
    / "dashboard"
    / "lambda"
    / "ingest"
    / "lambda_ingest.py"
)


class FakeTable:
    """genai_laboratory as a list of committed rows, with real transactions."""

    def __init__(self, rows=()):
        self.rows = list(rows)


class FakeConnection:
    """Enough of pg8000.native.Connection for _insert_rows."""

    table = None
    fail_on_model = None

    def __init__(self, **_):
        self._pending = None
        self._locks = set()

    def run(self, sql, **params):
        sql = " ".join(sql.split())
        if sql == "START TRANSACTION":
            self._pending = list(self.table.rows)
        elif sql == "COMMIT":
            self.table.rows, self._pending = self._pending, None
            self._locks.clear()
        elif sql == "ROLLBACK":
            self._pending = None
            self._locks.clear()
        elif sql == "SELECT pg_advisory_xact_lock(hashtext(:staging_folder))":
            assert self._pending is not None, "lock taken outside a transaction"
            self._locks.add(params["staging_folder"])
        elif sql.startswith("DELETE FROM genai_laboratory"):
            # Without the folder's lock, a concurrent attempt could insert too
            assert params["staging_folder"] in self._locks, "delete without the lock"
            self._pending = [
                r
                for r in self._pending
                if r["environment"].get("staging_folder") != params["staging_folder"]
            ]
        elif sql.startswith("INSERT INTO genai_laboratory"):
            if params["model_id"] == self.fail_on_model:
                raise RuntimeError("invalid input syntax for type json")
            row = {k: v for k, v in params.items()}
            for key in (
                "model_modifiers",
                "components",
                "accuracy_results",
                "environment",
            ):
                row[key] = json.loads(row[key])
            self._pending.append(row)
        else:
            raise AssertionError(f"unexpected SQL: {sql}")

    def close(self):
        pass


class FakeAws:
    """The S3 and Secrets Manager calls the Lambda makes, on an in-memory bucket."""

    exceptions = types.SimpleNamespace(NoSuchKey=KeyError)

    def __init__(self):
        self.objects = {}
        self.fail_next_delete = False

    def get_secret_value(self, SecretId):
        return {"SecretString": json.dumps({"password": "pw"})}

    def get_object(self, Bucket, Key):
        return {"Body": io.BytesIO(self.objects[Key].encode())}

    def get_paginator(self, _):
        objects = self.objects

        class _Paginator:
            def paginate(self, Bucket, Prefix, Delimiter):
                keys = [k for k in objects if k.startswith(Prefix)]
                keys = [k for k in keys if Delimiter not in k[len(Prefix) :]]
                yield {"Contents": [{"Key": k, "Size": 1} for k in keys]}

        return _Paginator()

    def delete_objects(self, Bucket, Delete):
        if self.fail_next_delete:
            self.fail_next_delete = False
            raise TimeoutError("Task timed out")
        for obj in Delete["Objects"]:
            del self.objects[obj["Key"]]


@pytest.fixture
def ingest(monkeypatch):
    for name in ("STAGING_BUCKET", "ARTIFACTS_BUCKET", "RESULTS_BUCKET", "DB_HOST"):
        monkeypatch.setenv(name, name.lower())
    for name in ("DB_NAME", "DB_USER", "DB_SECRET_ARN"):
        monkeypatch.setenv(name, name.lower())

    boto3 = types.ModuleType("boto3")
    client = FakeAws()
    boto3.client = lambda *a, **k: client
    pg8000 = types.ModuleType("pg8000")
    pg8000.native = types.ModuleType("pg8000.native")
    pg8000.native.Connection = FakeConnection
    monkeypatch.setitem(sys.modules, "boto3", boto3)
    monkeypatch.setitem(sys.modules, "pg8000", pg8000)
    monkeypatch.setitem(sys.modules, "pg8000.native", pg8000.native)

    spec = importlib.util.spec_from_file_location("lambda_ingest", LAMBDA_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    FakeConnection.table = FakeTable()
    FakeConnection.fail_on_model = None
    module.fake_aws = client
    return module


def _cell(value):
    """A JSON cell as the CSV reader hands it to the Lambda."""
    text = json.dumps(value, separators=(",", ":"))
    return '"' + text.replace('"', '""') + '"'


def _row(model_id, folder, ppl=12.5):
    return {
        "model_type": "llama",
        "model_id": model_id,
        "model_modifiers": _cell({"context_length": 4096}),
        "precision": _cell({}),
        "components": _cell({"backbone": {"steps": []}}),
        "accuracy_results": _cell({"PPL": {"result": ppl}}),
        "export": "",
        "environment": json.dumps({"run_id": "1", "staging_folder": folder}),
        "run_group": "",
        "analysis": "",
        "report": "",
    }


def test_a_retry_replaces_the_rows_of_its_folder(ingest):
    other = _row("org/other", "1/onnx/")
    ingest._insert_rows([other], "1/onnx/")
    rows = [_row("org/a", "1/torch/"), _row("org/b", "1/torch/")]

    ingest._insert_rows(rows, "1/torch/")
    ingest._insert_rows(rows, "1/torch/")

    stored = sorted(r["model_id"] for r in FakeConnection.table.rows)
    assert stored == ["org/a", "org/b", "org/other"]


def test_a_failing_row_stores_none_of_its_set(ingest):
    ingest._insert_rows([_row("org/a", "1/torch/")], "1/torch/")
    FakeConnection.fail_on_model = "org/c"

    with pytest.raises(RuntimeError):
        ingest._insert_rows(
            [_row("org/b", "1/torch/"), _row("org/c", "1/torch/")], "1/torch/"
        )

    assert [r["model_id"] for r in FakeConnection.table.rows] == ["org/a"]


def test_nan_and_infinity_are_stored_as_null(ingest):
    # Older CSVs write a non-finite metric as a bare NaN token
    row = _row("org/a", "1/torch/")
    row["accuracy_results"] = (
        '"{""PPL"":{""result"":NaN},""MMLU"":{""result"":Infinity}}"'
    )

    ingest._insert_rows([row], "1/torch/")

    (stored,) = FakeConnection.table.rows
    assert stored["accuracy_results"] == {
        "PPL": {"result": None},
        "MMLU": {"result": None},
    }


def test_a_retried_upload_is_stored_once(ingest):
    rows = [_row("org/a", ""), _row("org/b", "")]
    for row in rows:
        # As the profiler writes it, before the handler rewrites it
        row["environment"] = _cell({"python": "3.12", "note": ""})
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    ingest.fake_aws.objects = {
        "7/torch/profiling_data.csv": out.getvalue(),
        "7/torch/run_metadata.json": json.dumps({"run_id": "7", "variant": "torch"}),
    }
    event = {
        "Records": [
            {
                "s3": {
                    "bucket": {"name": "staging"},
                    "object": {"key": "7/torch/profiling_data.csv"},
                }
            }
        ]
    }
    # The first attempt stores its rows, then fails cleaning up staging
    ingest.fake_aws.fail_next_delete = True
    with pytest.raises(TimeoutError):
        ingest.handler(event, None)

    ingest.handler(event, None)

    stored = FakeConnection.table.rows
    assert sorted(r["model_id"] for r in stored) == ["org/a", "org/b"]
    assert {r["environment"]["staging_folder"] for r in stored} == {"7/torch/"}
    assert not ingest.fake_aws.objects
