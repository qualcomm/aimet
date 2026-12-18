-- Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
-- SPDX-License-Identifier: BSD-3-Clause

-- Needs attention: every config, across all jobs, that is Missing, Regressed
-- against its best recent level, or Regressed against the last release. One
-- row per problem, so a config worse than both baselines has two rows. Worst
-- first. A click on a row opens the Individual tab for that config. Same Δ
-- formatting as Configs vs baseline. No variables.

WITH scored AS (SELECT * FROM {{#SCORED_ID-genailab-regression-scored}} AS s),
{{snippet: genailab_regression_board}}
SELECT
  status_label                                                     AS "Status",
  CASE WHEN mode = 'release' THEN rel_branch ELSE 'best recent level' END AS "Against",
  cadence                                                          AS "Cadence",
  variant                                                          AS "Variant",
  config_label                                                     AS "Config",
  recipe_pipeline                                                  AS "Recipe Pipeline",
  ROUND(rt_delta, 4)                                               AS "Runtime Δ",
  ROUND(cuda_delta, 4)                                             AS "CUDA Δ",
  ROUND(ram_delta, 4)                                              AS "RAM Δ",
  CASE WHEN missed_runs > 0 THEN '—' ELSE COALESCE(acc_change, '') END AS "Accuracy",
  baseline_label                                                   AS "Baseline",
  to_char((created_at)::timestamptz AT TIME ZONE 'UTC', 'YYYY-MM-DD') AS "Last run",
  left(commit_sha, 7)                                              AS "Commit",
  config_key                                                       AS "Config key"
FROM board_status
-- Missing is the same in both modes, so it is listed once
WHERE (mode = 'best' AND bucket IN ('missing', 'regressed'))
   OR (mode = 'release' AND bucket = 'regressed')
ORDER BY
  CASE bucket WHEN 'missing' THEN 0 ELSE 1 END,
  GREATEST(rt_delta, cuda_delta, ram_delta) DESC NULLS LAST,
  cadence, variant, config_label, recipe_pipeline, mode
