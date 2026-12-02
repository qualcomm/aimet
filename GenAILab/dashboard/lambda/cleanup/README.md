# Cleanup Lambda

Source and build tooling for the cleanup Lambda function, which deletes old
export zips from the artifacts bucket: regression and acceptance runs' after
30 days, every run's after 180 days.

- **Trigger:** an EventBridge schedule (e.g. `rate(1 day)`)
- **Runtime:** python3.14, handler `lambda_cleanup.handler`
- **What it does:**
  - Selects the export URLs in the artifacts bucket that are due for deletion.
    It looks at every row that links to a URL, and the URL is due when either:
    - all of those rows have an `environment->>'run_mode'` that starts with
      `regression`, or is `acceptance`, and were created more than
      `SHORT_RETENTION_DAYS` ago, or
    - all of those rows were created more than `MAX_RETENTION_DAYS` ago,
      whatever their run mode.

    `run_mode` is only in the DB (the S3 key has the run id, not the mode), so
    the DB decides what is deleted. `regression_nightly` and
    `regression_weekly` are the scheduled and release runs, and `acceptance` is
    the push and PR runs. Rows ingested before the modes were split log all of
    those as plain `regression`, which the `regression` prefix also matches. `recipe_collection` and
    `ad_hoc` runs, and rows with no `run_mode` (ingested before CI wrote
    `run_metadata.json`), only expire under `MAX_RETENTION_DAYS`. A row with
    no `created_at` never expires.
  - Deletes those objects from the artifacts bucket. Each one is logged with
    the rule that expired it.
  - Sets `export_expired_at` on their rows. The dashboard queries then show
    `expired <date>` in place of the link, instead of a link that fails with
    S3's 403. The `export` URL stays as a record, no other column is written,
    and rows already marked are skipped on later runs.

  The results bucket and the staging bucket are not touched; a cleaned-up row
  keeps its `report` link.
- **Dry run:** invoke with the event `{"dry_run": true}` (a Lambda console test
  event) to log what would be deleted without deleting anything. Do this
  before enabling the schedule.
- **Config:** env vars `ARTIFACTS_BUCKET` (`genai-laboratory-artifacts`),
  `SHORT_RETENTION_DAYS` (default `30`), `MAX_RETENTION_DAYS` (default
  `180`), `DB_HOST`, `DB_NAME`, `DB_USER`, `DB_SECRET_ARN` (set on the
  function). The function fails to start if `MAX_RETENTION_DAYS` is below
  `SHORT_RETENTION_DAYS`. The run modes that get the short retention are the
  `LIKE` patterns in `SHORT_RETENTION_RUN_MODES` in the source. The DB password is read from Secrets Manager at
  runtime.
- **Access:** the function's role needs `s3:DeleteObject` on the artifacts
  bucket and `secretsmanager:GetSecretValue` on the DB secret. Give it its own
  DB user that can update only the one column it writes:
  ```sql
  GRANT SELECT ON genai_laboratory TO <cleanup_user>;
  GRANT UPDATE (export_expired_at) ON genai_laboratory TO <cleanup_user>;
  ```
  It reaches RDS and Secrets Manager the same way as the ingest Lambda, so give
  it the same VPC, subnets and security group.
- **Schema:** the `genai_laboratory` table needs an `export_expired_at
  timestamptz` column. Add it **before** updating the dashboard questions
  (their SQL reads it) or deploying this function:
  `ALTER TABLE genai_laboratory ADD COLUMN IF NOT EXISTS export_expired_at timestamptz;`
- **Versioning:** if the artifacts bucket is versioned, a delete only adds a
  delete marker. The storage is freed only once a lifecycle rule expires the
  noncurrent versions.

## Build

```bash
bash build.sh          # produces build/function.zip
```

`build.sh` installs `requirements.txt` for the Lambda platform
(`manylinux2014_x86_64`) and zips it with the handler.

## Deploy

Upload `build/function.zip` via the **Lambda web console**:

> Lambda → *(the cleanup function)* → **Code** → **Upload from** → **.zip file**

No credentials or local env config are needed to build.

## Files

| File | Purpose |
|------|---------|
| `lambda_cleanup.py` | function source |
| `requirements.txt` | runtime deps (`pg8000`, `boto3`) |
| `build.sh` | build `build/function.zip` |
| `build/` | generated bundle output — gitignored |
