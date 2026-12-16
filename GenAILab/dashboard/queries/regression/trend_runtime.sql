-- Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
-- SPDX-License-Identifier: BSD-3-Clause

-- Recipe runtime against its baselines for the selected config. Visualization:
-- Line; x = Run, series = Series, y = Runtime (min). Series settings: Total
-- solid, Baseline dashed, Release dotted; replace missing values with Nothing.
-- A separate chart from the stacked one, so the baseline is never stacked.
--
-- Variable (text, required): config, a config key from the Config filter.

WITH scored AS (SELECT * FROM {{#SCORED_ID-genailab-regression-scored}} AS s),
{{snippet: genailab_regression_config_runs}}
SELECT "Run", "Series", "Runtime (min)"
FROM (
  SELECT cs.run_seq, 1 AS o, cs.run_label AS "Run", 'Total' AS "Series",
         ROUND(cs.runtime_min, 2) AS "Runtime (min)"
  FROM cfg_series cs
  UNION ALL
  SELECT cs.run_seq, 2, cs.run_label, 'Baseline', ROUND(cs.rt_best, 2)
  FROM cfg_series cs
  UNION ALL
  SELECT cs.run_seq, 3, cs.run_label, CONCAT('Release (', cfg.rel_branch, ')'), ROUND(cfg.rt_rel, 2)
  FROM cfg_series cs CROSS JOIN cfg
  WHERE cfg.rt_rel IS NOT NULL
) t
ORDER BY run_seq, o
