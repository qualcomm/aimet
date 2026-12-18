-- Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
-- SPDX-License-Identifier: BSD-3-Clause

-- Config summary: the Individual tab's header card. One row for the selected
-- config: what it is, how its latest run scores against both baselines, and
-- the run. A click on Config goes back to the Framework tab for its job
-- (README.md).
--
-- Variable (text, required): config, a config key from the Config filter.

WITH scored AS (SELECT * FROM {{#SCORED_ID-genailab-regression-scored}} AS s),
{{snippet: genailab_regression_board}},
summary AS (
  SELECT * FROM board_status WHERE config_key = {{config}}
),
best AS (SELECT * FROM summary WHERE mode = 'best'),
rel  AS (SELECT * FROM summary WHERE mode = 'release')
SELECT
  b.cadence                                                        AS "Cadence",
  b.variant                                                        AS "Variant",
  b.config_label                                                   AS "Config",
  b.recipe_pipeline                                                AS "Recipe Pipeline",
  b.status_label                                                   AS "vs best recent level",
  CASE WHEN r.vs_release THEN r.status_label ELSE 'not in the last release' END AS "vs last release",
  CASE WHEN b.missed_runs > 0 THEN '—' ELSE CONCAT(ROUND(b.runtime_min, 1), ' min') END AS "Runtime",
  CASE WHEN b.missed_runs > 0 THEN '—' ELSE CONCAT(ROUND(b.cuda_gb, 1), ' GB') END      AS "CUDA peak",
  CASE WHEN b.missed_runs > 0 THEN '—' ELSE CONCAT(ROUND(b.ram_gb, 1), ' GB') END       AS "RAM peak",
  CASE WHEN b.missed_runs > 0 THEN '—' ELSE COALESCE(b.acc_change, '') END                AS "Accuracy vs best",
  CASE WHEN r.missed_runs > 0 THEN '—' ELSE COALESCE(r.acc_change, '') END                AS "Accuracy vs release",
  to_char((b.created_at)::timestamptz AT TIME ZONE 'UTC', 'YYYY-MM-DD') AS "Last run",
  left(b.commit_sha, 7)                                            AS "Commit",
  b.gpu_name                                                       AS "GPU",
  b.run_url                                                        AS "Run",
  b.recipe_details                                                 AS "Recipe Details"
FROM best b JOIN rel r USING (config_key)
