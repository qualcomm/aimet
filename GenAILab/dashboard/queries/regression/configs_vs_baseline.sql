-- Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
-- SPDX-License-Identifier: BSD-3-Clause

-- Configs vs baseline: one row per regression config, its latest develop run
-- against the baseline the Compare filter picks. Worst first. Accuracy lists
-- the metrics whose change passed their floors, each marked ▲ (worse) or ▼
-- (better); the Individual tab has each metric's history.
--
-- Variables (text): compare, 'best' or 'release', default 'best'; optional
-- cadence ('nightly' / 'weekly'), variant ('torch' / 'onnx') and status (a
-- Status counts bucket: missing, regressed, improved, within_noise or
-- provisional). Conditional formatting goes on the three Δ columns
-- (README.md); a Δ is only filled in when the change passes both noise floors.
-- Cadence, Variant and Config key are what a click passes to the Individual tab.

WITH scored AS (SELECT * FROM {{#SCORED_ID-genailab-regression-scored}} AS s),
{{snippet: genailab_regression_board}}
SELECT
  status_label                                                     AS "Status",
  cadence                                                          AS "Cadence",
  variant                                                          AS "Variant",
  config_label                                                     AS "Config",
  recipe_pipeline                                                  AS "Recipe Pipeline",
  ROUND(rt_delta, 4)                                               AS "Runtime Δ",
  CASE WHEN missed_runs > 0
       THEN CONCAT('last seen ', to_char((created_at)::timestamptz AT TIME ZONE 'UTC', 'YYYY-MM-DD'), ' · ', left(commit_sha, 7))
       WHEN rt_base IS NULL THEN CONCAT(ROUND(runtime_min, 1), ' min')
       ELSE CONCAT(ROUND(rt_base, 1), ' → ', ROUND(runtime_min, 1), ' min') END   AS "Runtime",
  ROUND(cuda_delta, 4)                                             AS "CUDA Δ",
  CASE WHEN missed_runs > 0 THEN '—'
       WHEN cuda_base IS NULL THEN CONCAT(ROUND(cuda_gb, 1), ' GB')
       ELSE CONCAT(ROUND(cuda_base, 1), ' → ', ROUND(cuda_gb, 1), ' GB') END       AS "CUDA peak",
  ROUND(ram_delta, 4)                                              AS "RAM Δ",
  CASE WHEN missed_runs > 0 THEN '—'
       WHEN ram_base IS NULL THEN CONCAT(ROUND(ram_gb, 1), ' GB')
       ELSE CONCAT(ROUND(ram_base, 1), ' → ', ROUND(ram_gb, 1), ' GB') END         AS "RAM peak",
  CASE WHEN missed_runs > 0 THEN '—' ELSE COALESCE(acc_change, '') END AS "Accuracy",
  baseline_label                                                   AS "Baseline",
  to_char((created_at)::timestamptz AT TIME ZONE 'UTC', 'YYYY-MM-DD')                                AS "Last run",
  left(commit_sha, 7)                                              AS "Commit",
  run_url                                                          AS "Run",
  recipe_details                                                   AS "Recipe Details",
  config_key                                                       AS "Config key"
FROM board_status
WHERE mode = {{compare}}
  [[AND cadence = {{cadence}}]]
  [[AND variant = {{variant}}]]
  [[AND bucket = {{status}}]]
ORDER BY
  CASE status WHEN 'missing' THEN 0 WHEN 'regressed' THEN 1 WHEN 'improved' THEN 2
              WHEN 'first' THEN 3 ELSE 4 END,
  provisional,
  GREATEST(rt_delta, cuda_delta, ram_delta) DESC NULLS LAST,
  cadence, variant, config_label, recipe_pipeline
