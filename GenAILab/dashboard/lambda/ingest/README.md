# Ingest Lambda

Source and build tooling for the ingest Lambda function — the pipeline step
that turns an uploaded export into database rows plus a long-term artifact
copy.

- **Trigger:** `s3:ObjectCreated:*` on the staging bucket, for a
  `profiling_data.csv` upload. The trigger's filter must match nested keys,
  e.g. a suffix filter on `profiling_data.csv`.
- **Staging layout:** each upload set has its own folder, the one its
  `profiling_data.csv` is in:
  - `<run_id>/<variant>/` for one job per variant;
  - `<run_id>/<variant>/<item>/` when a run has several jobs for a variant;
  - `<run_id>/onnx/secondary/` for the torch job's secondary ONNX evaluation.

  The function reads, moves and deletes only that folder's own objects, never a
  subfolder's, and takes the variant from the folder's `run_metadata.json`.
- **Runtime:** python3.14, handler `lambda_ingest.handler`
- **What it does:** moves each model's two zips from staging, date-partitioned
  under `exports/` (multipart for >5 GB):
  - `<export>.zip` (model files, `config.yaml`, `profiling_data.*`,
    `analysis/`) to the artifacts bucket
  - `<export>_results.zip` (the same without the model files) to the results
    bucket

  It writes their URLs into the `export` and `report` columns, then replaces
  the folder's rows in the Postgres analytics DB in one transaction, and
  finally cleans up that staging folder.
  - Each row's `environment` records its `staging_folder`. An attempt first
    deletes the rows already stored for its folder, so a Lambda retry never
    adds a second copy. A transaction-scoped advisory lock on the folder makes
    two attempts at once (S3 can deliver an event twice) run one after the
    other.
  - A row that fails rolls back the whole set, so a set is stored completely
    or not at all.
  - NaN and Infinity, which Postgres JSON doesn't accept, are stored as null.
- **Config:** env vars `STAGING_BUCKET`, `ARTIFACTS_BUCKET`
  (`genai-laboratory-artifacts`), `RESULTS_BUCKET`, `DB_HOST`, `DB_NAME`,
  `DB_USER` (set on the function). The DB password is read from Secrets Manager
  at runtime.
- **Buckets:** both long-term buckets need public read (the dashboard links are
  plain https URLs), and the function's role needs `s3:PutObject` and
  `s3:AbortMultipartUpload` on each.
- **Schema:** the `genai_laboratory` table needs `analysis jsonb` and
  `report text` columns
  (`ALTER TABLE genai_laboratory ADD COLUMN IF NOT EXISTS analysis jsonb,
  ADD COLUMN IF NOT EXISTS report text;`).
- **DB grants:** the function's DB user needs `INSERT` and `DELETE` on
  `genai_laboratory`, and `SELECT` on its `environment` column for the
  delete's filter
  (`GRANT INSERT, DELETE ON genai_laboratory TO <user>;
  GRANT SELECT (environment) ON genai_laboratory TO <user>;`).

## Build

```bash
bash build.sh          # produces build/function.zip
```

`build.sh` installs `requirements.txt` for the Lambda platform
(`manylinux2014_x86_64`) and zips it with the handler.

## Deploy

Upload `build/function.zip` via the **Lambda web console**:

> Lambda → *(the ingest function)* → **Code** → **Upload from** → **.zip file**

No credentials or local env config are needed to build.

## Files

| File | Purpose |
|------|---------|
| `lambda_ingest.py` | function source |
| `requirements.txt` | runtime deps (`pg8000`, `boto3`) |
| `build.sh` | build `build/function.zip` |
| `build/` | generated bundle output — gitignored |
