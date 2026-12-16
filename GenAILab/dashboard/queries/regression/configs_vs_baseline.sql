-- Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
-- SPDX-License-Identifier: BSD-3-Clause

-- Configs vs baseline: one row per regression config, its latest develop run
-- against the baseline the Compare filter picks. Worst first.
--
-- Variables (text): compare, 'best' or 'release', default 'best'; optional
-- cadence ('nightly' / 'weekly') and variant ('torch' / 'onnx').
-- Conditional formatting goes on the three Δ columns (README.md); a Δ is only
-- filled in when the change passes both noise floors.

WITH scored AS (SELECT * FROM {{#SCORED_ID-genailab-regression-scored}} AS s),
{{snippet: genailab_regression_board}}
SELECT
  CASE status
    WHEN 'missing'   THEN '✕ Missing'
    WHEN 'regressed' THEN '▲ Regressed'
    WHEN 'improved'  THEN '▼ Improved'
    WHEN 'first'     THEN '○ First run'
    ELSE '✓ Within noise'
  END || CASE WHEN provisional THEN ' (provisional)' ELSE '' END   AS "Status",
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
  CASE
    WHEN missed_runs > 0 THEN CONCAT('missed ', missed_runs, ' of the last 2 runs')
    WHEN vs_release THEN CONCAT(rel_branch, ' · ', to_char((rel_at)::timestamptz AT TIME ZONE 'UTC', 'YYYY-MM-DD'), ' · ', left(rel_sha, 7))
    WHEN base_n = 0 THEN 'none yet'
    WHEN base_n < 3 THEN CONCAT('median of ', base_n, ' earlier run', CASE WHEN base_n > 1 THEN 's' END)
    ELSE CONCAT('best 3-run median of ', base_n, ' runs since ', to_char((base_from)::timestamptz AT TIME ZONE 'UTC', 'YYYY-MM-DD'))
  END || CASE WHEN release_fallback AND missed_runs = 0 THEN ' (not in the last release)' ELSE '' END
                                                                   AS "Baseline",
  to_char((created_at)::timestamptz AT TIME ZONE 'UTC', 'YYYY-MM-DD')                                AS "Last run",
  left(commit_sha, 7)                                              AS "Commit",
  run_url                                                          AS "Run",
  recipe_details                                                   AS "Recipe Details",
  config_key                                                       AS "Config key"
FROM board_status
WHERE TRUE
  [[AND cadence = {{cadence}}]]
  [[AND variant = {{variant}}]]
ORDER BY
  CASE status WHEN 'missing' THEN 0 WHEN 'regressed' THEN 1 WHEN 'improved' THEN 2
              WHEN 'first' THEN 3 ELSE 4 END,
  provisional,
  GREATEST(rt_delta, cuda_delta, ram_delta) DESC NULLS LAST,
  cadence, variant, config_label, recipe_pipeline
