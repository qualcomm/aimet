# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

"""
Lambda function to delete old export zips from the artifacts bucket.

Run on a schedule (EventBridge). This function:
1. Finds the export zips that are due for deletion: those that only regression
   (any run mode starting with "regression") and acceptance rows older than
   SHORT_RETENTION_DAYS link to, and those that only rows older than
   MAX_RETENTION_DAYS link to, whatever their run mode.
   The run mode is only recorded in the DB (the S3 key carries the run id, not
   the mode), so the DB decides what goes.
2. Deletes those zips from the artifacts bucket
3. Sets export_expired_at on their rows, so the dashboard shows the export as
   expired instead of a dead link. The export URL stays as a record, and no
   other column is written.

The results bucket (config, profiling data, analysis report) and the staging
bucket are not touched, so a cleaned-up row keeps its report link.

Invoke with {"dry_run": true} (e.g. a Lambda console test event) to only log
what would be deleted.

Environment variables:
    ARTIFACTS_BUCKET:          Long-term S3 bucket for the export zips
    SHORT_RETENTION_DAYS: Age in days past which regression and acceptance
                          exports go (default 30)
    MAX_RETENTION_DAYS:   Age in days past which every export goes
                          (default 180)
    DB_HOST:              RDS endpoint
    DB_NAME:              Database name
    DB_USER:              Database user
    DB_SECRET_ARN:        Secrets Manager secret holding the database password
"""

import datetime
import json
import os

import logging

import boto3
import pg8000.native

logger = logging.getLogger()
logger.setLevel(logging.INFO)

s3 = boto3.client("s3")
sm = boto3.client("secretsmanager", region_name="us-west-1")

ARTIFACTS_BUCKET = os.environ["ARTIFACTS_BUCKET"]
SHORT_RETENTION_DAYS = int(os.environ.get("SHORT_RETENTION_DAYS", "30"))
MAX_RETENTION_DAYS = int(os.environ.get("MAX_RETENTION_DAYS", "180"))
DB_HOST = os.environ["DB_HOST"]
DB_NAME = os.environ["DB_NAME"]
DB_USER = os.environ["DB_USER"]
DB_SECRET_ARN = os.environ["DB_SECRET_ARN"]

# LIKE patterns for the run modes whose exports go after SHORT_RETENTION_DAYS:
# the scheduled and release runs (regression_nightly, regression_weekly) and the
# push and PR runs (acceptance). "regression%" also matches the plain
# "regression" of rows ingested before the modes were split, which covers push
# and PR runs too. recipe_collection and ad_hoc exports, and rows with no run
# mode, only go after MAX_RETENTION_DAYS.
SHORT_RETENTION_RUN_MODES = ["regression%", "acceptance"]

# Fails before anything is deleted on a typo such as MAX_RETENTION_DAYS=18
if MAX_RETENTION_DAYS < SHORT_RETENTION_DAYS:
    raise ValueError(
        f"MAX_RETENTION_DAYS ({MAX_RETENTION_DAYS}) is below "
        f"SHORT_RETENTION_DAYS ({SHORT_RETENTION_DAYS})"
    )

_secret_resp = sm.get_secret_value(SecretId=DB_SECRET_ARN)
DB_PASSWORD = json.loads(_secret_resp["SecretString"])["password"]

# The ingest Lambda writes the export column as this URL + the object key, with
# the key under exports/. A row whose export doesn't match is never touched.
_ARTIFACTS_URL = f"https://{ARTIFACTS_BUCKET}.s3.amazonaws.com/"

# For log lines: "regression*/acceptance"
_SHORT_RETENTION_LABEL = "/".join(
    p.replace("%", "*") for p in SHORT_RETENTION_RUN_MODES
)

# delete_objects takes at most 1000 keys per call
_DELETE_BATCH = 1000


def handler(event, context):
    dry_run = bool((event or {}).get("dry_run", False))
    now = datetime.datetime.now(datetime.timezone.utc)
    short_cutoff = now - datetime.timedelta(days=SHORT_RETENTION_DAYS)
    cutoff = now - datetime.timedelta(days=MAX_RETENTION_DAYS)
    logger.info(
        "Cleaning up %s exports created before %s and all exports created before %s%s",
        _SHORT_RETENTION_LABEL,
        short_cutoff.isoformat(),
        cutoff.isoformat(),
        " (dry run)" if dry_run else "",
    )

    conn = pg8000.native.Connection(
        host=DB_HOST,
        database=DB_NAME,
        user=DB_USER,
        password=DB_PASSWORD,
    )
    try:
        # 1. Find the expired exports
        expired = _expired_exports(conn, short_cutoff, cutoff)
        urls = list(expired)
        logger.info("Found %d expired exports", len(urls))
        for url, reason in expired.items():
            logger.info(
                "%s %s (%s)", "Would delete" if dry_run else "Deleting", url, reason
            )

        if dry_run:
            return {
                "statusCode": 200,
                "body": f"Would delete {len(urls)} expired exports",
            }

        # 2. Delete them from the artifacts bucket
        deleted = _delete_exports(urls)
        logger.info("Deleted %d of %d exports", len(deleted), len(urls))

        # 3. Mark their rows expired. This runs after the delete, so if it
        # fails the rows stay unmarked and the next run retries both steps
        # (deleting a missing key is a no-op).
        if deleted:
            conn.run(
                "UPDATE genai_laboratory SET export_expired_at = :now"
                " WHERE export = ANY(:urls) AND export_expired_at IS NULL",
                now=now,
                urls=deleted,
            )
            conn.run("COMMIT")
            logger.info("Marked %d exports expired", len(deleted))
    finally:
        conn.close()

    if len(deleted) < len(urls):
        raise RuntimeError(f"Failed to delete {len(urls) - len(deleted)} exports")

    return {
        "statusCode": 200,
        "body": f"Deleted {len(deleted)} expired exports",
    }


def _expired_exports(conn, short_cutoff, cutoff):
    """Return {export URL: why it expired} for the exports due for deletion.

    An export is due when every row that links to it was created before cutoff,
    or when every row that links to it has a run mode in
    SHORT_RETENTION_RUN_MODES (LIKE patterns) and was created before
    short_cutoff. A row
    without a run_mode (ingested before CI wrote run_metadata.json) is not in
    that list, so only cutoff applies to it. Rows already marked expired are
    skipped.
    """
    rows = conn.run(
        "SELECT export, max(created_at) < :cutoff FROM genai_laboratory"
        " WHERE export LIKE :prefix AND export_expired_at IS NULL"
        " GROUP BY export"
        " HAVING max(created_at) < :cutoff"
        "    OR (bool_and(COALESCE(environment->>'run_mode', '') LIKE ANY(:short_modes))"
        "        AND max(created_at) < :short_cutoff)",
        prefix=f"{_ARTIFACTS_URL}exports/%",
        cutoff=cutoff,
        short_modes=SHORT_RETENTION_RUN_MODES,
        short_cutoff=short_cutoff,
    )
    return {
        url: f"over {MAX_RETENTION_DAYS} days old"
        if past_max_retention
        else f"{_SHORT_RETENTION_LABEL} run over {SHORT_RETENTION_DAYS} days old"
        for url, past_max_retention in rows
    }


def _delete_exports(urls):
    """Delete each URL's object from the artifacts bucket.

    Returns the URLs whose object is gone (a key that was already missing
    counts as deleted).
    """
    url_by_key = {url.removeprefix(_ARTIFACTS_URL): url for url in urls}
    keys = list(url_by_key)
    deleted = []

    for start in range(0, len(keys), _DELETE_BATCH):
        batch = keys[start : start + _DELETE_BATCH]
        resp = s3.delete_objects(
            Bucket=ARTIFACTS_BUCKET,
            Delete={"Objects": [{"Key": key} for key in batch], "Quiet": True},
        )
        # Quiet mode reports only the keys that failed
        failed = set()
        for err in resp.get("Errors", []):
            logger.error("Failed to delete %s: %s", err["Key"], err.get("Message"))
            failed.add(err["Key"])
        deleted.extend(url_by_key[key] for key in batch if key not in failed)

    return deleted
