# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

"""
Lambda function to ingest GenAI scorecard results from a staging S3 bucket.

Triggered by a CSV upload to the staging bucket. This function:
1. Moves each model's export zip from staging to the artifacts bucket, and its
   results zip (config, profiling data, analysis-pass report; no model data)
   to the results bucket, both under exports/
2. Reads the CSV, rewrites export_location to the public S3 URL of each export
   zip and sets report to the URL of its results zip
3. Replaces the upload set's rows in the RDS PostgreSQL database, in one
   transaction: the rows of an earlier attempt at the same staging folder are
   deleted first, so a Lambda retry never duplicates them, and a failing row
   leaves none of the set behind. NaN and Infinity, which Postgres JSON lacks,
   are stored as null.

S3 layout (uploaded by GitHub Actions). Each upload set lives in its own
staging folder, which is the folder its profiling_data.csv is in:
    <folder>/profiling_data.csv
    <folder>/run_metadata.json
    <folder>/<export_dir>.zip
    <folder>/<export_dir>_results.zip
where <folder> is <run_id>/<variant>, <run_id>/<variant>/<item> when one run
uploads several sets for a variant, or <run_id>/onnx/secondary for the torch
job's secondary ONNX evaluation. Only a folder's own objects are read, moved
and deleted, never those in a subfolder, so sets never touch each other.

Environment variables:
    STAGING_BUCKET:   S3 bucket where GitHub Actions uploads results
    ARTIFACTS_BUCKET: Long-term S3 bucket for the export zips
    RESULTS_BUCKET:   Long-term S3 bucket for the results zips (no model data)
    DB_HOST:          RDS endpoint
    DB_NAME:          Database name
    DB_USER:          Database user
    DB_PASSWORD:      Database password (use Secrets Manager in production)
"""

import csv
import sys
import io
import json
import os
import re
import urllib.parse

import logging

import boto3
import pg8000.native

csv.field_size_limit(sys.maxsize)

logger = logging.getLogger()
logger.setLevel(logging.INFO)

s3 = boto3.client("s3")
sm = boto3.client("secretsmanager", region_name="us-west-1")

STAGING_BUCKET = os.environ["STAGING_BUCKET"]
ARTIFACTS_BUCKET = os.environ["ARTIFACTS_BUCKET"]
RESULTS_BUCKET = os.environ["RESULTS_BUCKET"]
DB_HOST = os.environ["DB_HOST"]
DB_NAME = os.environ["DB_NAME"]
DB_USER = os.environ["DB_USER"]
DB_SECRET_ARN = os.environ["DB_SECRET_ARN"]

_secret_resp = sm.get_secret_value(SecretId=DB_SECRET_ARN)
DB_PASSWORD = json.loads(_secret_resp["SecretString"])["password"]


def handler(event, context):
    record = event["Records"][0]
    bucket = record["s3"]["bucket"]["name"]
    csv_key = urllib.parse.unquote_plus(record["s3"]["object"]["key"])
    logger.info("Triggered by %s/%s", bucket, csv_key)

    # csv_key looks like <run_id>/<variant>[/<item>]/profiling_data.csv
    parts = csv_key.split("/")
    run_id = parts[0]
    staging_prefix = csv_key.rsplit("/", 1)[0] + "/"

    # 1. Read run metadata if available
    run_metadata = _read_run_metadata(bucket, f"{staging_prefix}run_metadata.json")
    logger.info("Run metadata: %s", run_metadata)
    # The metadata names the variant; older uploads only carry it in the key
    variant = run_metadata.get("variant") or parts[1]

    # 2. Move artifact zips from staging to the artifacts bucket
    export_url_map = _move_artifacts(staging_prefix, run_id)
    logger.info(
        "Moved %d artifacts: %s", len(export_url_map), list(export_url_map.keys())
    )

    # 3. Move results zips from staging to the results bucket
    results_url_map = _move_results(staging_prefix, run_id)
    logger.info(
        "Moved %d results: %s", len(results_url_map), list(results_url_map.keys())
    )

    # 4. Read CSV, rewrite export/report URLs, insert into DB
    csv_body = s3.get_object(Bucket=bucket, Key=csv_key)["Body"].read().decode("utf-8")
    rows = list(csv.DictReader(io.StringIO(csv_body)))
    logger.info("Read %d rows from CSV", len(rows))

    for row in rows:
        row["report"] = ""
        local_export = row.get("export", "")
        if local_export:
            # Match local path to the zip filenames
            # Local export looks like: genai_output/exports/Llama-3.2-1B-Instruct_2026-03-04_143022
            dir_name = local_export.rstrip("/").split("/")[-1]
            row["export"] = export_url_map.get(f"{dir_name}.zip", "")
            row["report"] = results_url_map.get(f"{dir_name}{_RESULTS_SUFFIX}", "")

        # Merge run metadata into the environment column, and record the staging
        # folder so a retry can replace this upload set's rows
        env = _json_field(row.get("environment"))
        env["run_type"] = "online"
        env.update(run_metadata)
        env["staging_folder"] = staging_prefix
        row["environment"] = json.dumps(env, allow_nan=False)

    logger.info("Inserting %d rows into database", len(rows))
    _insert_rows(rows, staging_prefix)
    logger.info("Insert complete")

    # 5. Clean up staging
    _delete_staging_objects(staging_prefix)
    logger.info("Staging cleanup complete for %s", staging_prefix)

    return {
        "statusCode": 200,
        "body": f"Ingested {len(rows)} rows from run {run_id}/{variant}",
    }


def _read_run_metadata(bucket, key):
    """Read run_metadata.json from S3. Returns dict or empty dict if not found."""
    try:
        body = s3.get_object(Bucket=bucket, Key=key)["Body"].read().decode("utf-8")
        return json.load(io.StringIO(body))
    except s3.exceptions.NoSuchKey:
        return {}


# Suffix CI gives the zip of an export's results (no model data)
_RESULTS_SUFFIX = "_results.zip"


def _date_partitioned_key(filename, run_id, suffix=".zip"):
    """Convert a flat zip filename into a date-partitioned S3 key.

    ``suffix`` is the part after the export dir's timestamp.

    Example: Llama-3.2-1B-Instruct_2026-03-04_143022.zip
          -> exports/2026/03/04/12345678/Llama-3.2-1B-Instruct_143022.zip
    """
    # Matches filenames like: ModelName_2026-03-04_143022<suffix>
    date_pattern = re.compile(
        rf"_(\d{{4}})-(\d{{2}})-(\d{{2}})_\d{{6}}{re.escape(suffix)}$"
    )
    match = date_pattern.search(filename)
    if not match:
        return f"exports/{run_id}/{filename}"
    year, month, day = match.groups()
    # Strip the date from the filename, keep the time
    short_name = filename.replace(f"_{year}-{month}-{day}", "")
    return f"exports/{year}/{month}/{day}/{run_id}/{short_name}"


MULTIPART_THRESHOLD = 5 * 1024 * 1024 * 1024  # 5 GB
MULTIPART_CHUNK = 500 * 1024 * 1024  # 500 MB per part


def _copy_s3_object(source_bucket, source_key, dest_bucket, dest_key, size):
    """Copy an S3 object, using multipart copy for files over 5 GB."""
    copy_source = {"Bucket": source_bucket, "Key": source_key}

    if size < MULTIPART_THRESHOLD:
        s3.copy_object(Bucket=dest_bucket, Key=dest_key, CopySource=copy_source)
        return

    mpu = s3.create_multipart_upload(Bucket=dest_bucket, Key=dest_key)
    upload_id = mpu["UploadId"]
    try:
        parts = []
        part_number = 1
        offset = 0
        while offset < size:
            end = min(offset + MULTIPART_CHUNK, size) - 1
            resp = s3.upload_part_copy(
                Bucket=dest_bucket,
                Key=dest_key,
                CopySource=copy_source,
                CopySourceRange=f"bytes={offset}-{end}",
                PartNumber=part_number,
                UploadId=upload_id,
            )
            parts.append(
                {"ETag": resp["CopyPartResult"]["ETag"], "PartNumber": part_number}
            )
            offset = end + 1
            part_number += 1

        s3.complete_multipart_upload(
            Bucket=dest_bucket,
            Key=dest_key,
            UploadId=upload_id,
            MultipartUpload={"Parts": parts},
        )
    except Exception:
        s3.abort_multipart_upload(Bucket=dest_bucket, Key=dest_key, UploadId=upload_id)
        raise


def _staging_objects(prefix):
    """Yield the staging objects directly in ``prefix``, not in its subfolders."""
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=STAGING_BUCKET, Prefix=prefix, Delimiter="/"):
        yield from page.get("Contents", [])


def _move_artifacts(staging_prefix, run_id):
    """Move artifact zips from staging to long-term bucket. Returns {filename: public_url}.

    Copies are performed in parallel using a thread pool so that multiple
    large zips don't sequentially exhaust the Lambda timeout.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    url_map = {}
    copy_jobs = []

    for obj in _staging_objects(staging_prefix):
        key = obj["Key"]
        if not key.endswith(".zip") or key.endswith(_RESULTS_SUFFIX):
            continue
        filename = key.split("/")[-1]
        dest_key = _date_partitioned_key(filename, run_id)
        url_map[filename] = f"https://{ARTIFACTS_BUCKET}.s3.amazonaws.com/{dest_key}"
        copy_jobs.append((key, dest_key, obj["Size"]))

    def _do_copy(args):
        src_key, dst_key, size = args
        _copy_s3_object(STAGING_BUCKET, src_key, ARTIFACTS_BUCKET, dst_key, size)

    with ThreadPoolExecutor(max_workers=len(copy_jobs) or 1) as pool:
        futures = [pool.submit(_do_copy, job) for job in copy_jobs]
        for f in as_completed(futures):
            f.result()  # raises if any copy failed

    return url_map


def _move_results(staging_prefix, run_id):
    """Move results zips from staging to the results bucket.

    Returns {filename: public_url}.

    A results zip holds one export's config, profiling data and analysis-pass
    report, without its model data. It lands at the same key as its export zip
    in the artifacts bucket, plus the _results suffix.

    Example: Llama-3.2-1B-Instruct_2026-03-04_143022_results.zip
          -> exports/2026/03/04/12345678/Llama-3.2-1B-Instruct_143022_results.zip
    """
    url_map = {}

    for obj in _staging_objects(staging_prefix):
        key = obj["Key"]
        if not key.endswith(_RESULTS_SUFFIX):
            continue
        filename = key.split("/")[-1]
        dest_key = _date_partitioned_key(filename, run_id, suffix=_RESULTS_SUFFIX)
        _copy_s3_object(STAGING_BUCKET, key, RESULTS_BUCKET, dest_key, obj["Size"])
        url_map[filename] = f"https://{RESULTS_BUCKET}.s3.amazonaws.com/{dest_key}"

    return url_map


def _clean_json_field(value):
    """Undo the double-quote escaping produced by dict_to_postgres_csv_json_field."""
    if not value:
        return "{}"
    return value.strip().strip('"').replace('""', '"')


def _json_field(value):
    """Parse a CSV JSON cell, reading NaN and Infinity as None.

    Postgres JSON has neither, so one non-finite metric would otherwise fail the
    whole upload set. Older CSVs write them as bare NaN tokens.
    """
    return json.loads(_clean_json_field(value), parse_constant=lambda _: None)


def _json_text(value):
    """A CSV JSON cell as JSON text Postgres accepts."""
    return json.dumps(_json_field(value), allow_nan=False)


def _insert_rows(rows, staging_prefix):
    """Replace the rows of one upload set in the RDS database, all or nothing.

    The rows of an earlier attempt at the same staging folder are deleted first,
    so a Lambda retry never adds a second copy, and a failure rolls back the
    whole set rather than leaving the rows before it. A transaction-scoped
    advisory lock on the folder runs concurrent attempts one after the other.
    """
    conn = pg8000.native.Connection(
        host=DB_HOST,
        database=DB_NAME,
        user=DB_USER,
        password=DB_PASSWORD,
    )
    try:
        conn.run("START TRANSACTION")
        # Two invocations for one folder (S3 can deliver an event twice) would
        # otherwise both delete, then both insert. The lock makes the second
        # wait, and its delete then sees the first one's committed rows.
        conn.run(
            "SELECT pg_advisory_xact_lock(hashtext(:staging_folder))",
            staging_folder=staging_prefix,
        )
        conn.run(
            "DELETE FROM genai_laboratory"
            " WHERE environment->>'staging_folder' = :staging_folder",
            staging_folder=staging_prefix,
        )
        for row in rows:
            run_group = row.get("run_group", "").strip() or None
            # Sparse: only runs with an analysis section carry one.
            analysis = row.get("analysis", "").strip()
            analysis = _json_text(analysis) if analysis else None
            conn.run(
                "INSERT INTO genai_laboratory"
                "    (model_type, model_id, model_modifiers, precision,"
                "     components, accuracy_results, export, environment, run_group,"
                "     analysis, report)"
                " VALUES (:model_type, :model_id, :model_modifiers, :precision,"
                "         :components, :accuracy_results, :export, :environment,"
                "         :run_group, :analysis, :report)",
                model_type=row["model_type"],
                model_id=row["model_id"],
                model_modifiers=_json_text(row["model_modifiers"]),
                precision=_json_text(row.get("precision")),
                components=_json_text(row["components"]),
                accuracy_results=_json_text(row["accuracy_results"]),
                export=row.get("export", ""),
                # Already plain JSON: the handler rewrote it
                environment=row["environment"],
                run_group=run_group,
                analysis=analysis,
                report=row.get("report", ""),
            )
        conn.run("COMMIT")
    except Exception:
        conn.run("ROLLBACK")
        raise
    finally:
        conn.close()


def _delete_staging_objects(staging_prefix):
    """Delete the staging objects directly in staging_prefix, not in its subfolders."""
    objects = [{"Key": obj["Key"]} for obj in _staging_objects(staging_prefix)]
    # delete_objects takes at most 1000 keys per call
    for start in range(0, len(objects), 1000):
        s3.delete_objects(
            Bucket=STAGING_BUCKET, Delete={"Objects": objects[start : start + 1000]}
        )
