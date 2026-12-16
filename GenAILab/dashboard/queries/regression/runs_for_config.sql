-- Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
-- SPDX-License-Identifier: BSD-3-Clause

-- Every develop run of the selected config, newest first, against the best
-- recent level before it. Conditional formatting as on the configs table; a
-- run with no result is highlighted (whole row, Runtime contains "No result").
--
-- Variable (text, required): config, a config key from the Config filter.

WITH scored AS (SELECT * FROM {{#SCORED_ID-genailab-regression-scored}} AS s),
{{snippet: genailab_regression_config_runs}}
SELECT
  cs.run_label                                                       AS "Date",
  left(cs.commit_sha, 7)                                             AS "Commit",
  CASE WHEN cs.missed THEN '✕ No result' ELSE CONCAT(ROUND(cs.runtime_min, 1), ' min') END AS "Runtime",
  ROUND(CASE WHEN cs.rt_sig_best THEN cs.rt_d_best END, 4)           AS "Runtime Δ",
  CASE WHEN cs.missed THEN '' ELSE CONCAT(ROUND(cs.cuda_gb, 1), ' GB') END AS "CUDA peak",
  ROUND(CASE WHEN cs.cuda_sig_best THEN cs.cuda_d_best END, 4)       AS "CUDA Δ",
  CASE WHEN cs.missed THEN '' ELSE CONCAT(ROUND(cs.ram_gb, 1), ' GB') END AS "RAM peak",
  ROUND(CASE WHEN cs.ram_sig_best THEN cs.ram_d_best END, 4)         AS "RAM Δ",
  CASE WHEN cs.missed THEN '' WHEN cs.base_n = 0 THEN 'none yet'
       WHEN cs.base_n < 3 THEN CONCAT('median of ', cs.base_n, ' earlier run', CASE WHEN cs.base_n > 1 THEN 's' END)
       ELSE CONCAT('best 3-run median of ', cs.base_n, ' runs') END    AS "Baseline",
  cs.run_url                                                         AS "Run"
FROM cfg_series cs
ORDER BY cs.run_seq DESC
