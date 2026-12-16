-- Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
-- SPDX-License-Identifier: BSD-3-Clause

-- Metabase SQL snippet "genailab_regression_peak_memory": the CUDA or RAM peak
-- by step for the selected config, with its baselines. It is the final SELECT
-- of cuda_peak_memory.sql and ram_peak_memory.sql, which put it after the
-- genailab_regression_config_runs snippet and a peak_metric CTE. That CTE has
-- one row with one column, metric: 'cuda' or 'ram'. Comments here must not
-- contain double curly braces: Metabase expands them even inside comments.

SELECT "Run", "Series", "Peak (GB)"
FROM (
  SELECT cs.run_seq, st.ord AS o, cs.run_label AS "Run", st.name AS "Series",
         ROUND((v.sv->>(CASE (SELECT metric FROM peak_metric) WHEN 'cuda' THEN 'cuda_gb' ELSE 'ram_gb' END))::numeric, 2) AS "Peak (GB)"
  FROM cfg_series cs
  CROSS JOIN cfg
  CROSS JOIN LATERAL jsonb_to_recordset(cfg.last_steps) AS st(ord int, name text)
  LEFT JOIN LATERAL (
    SELECT x AS sv FROM jsonb_array_elements(cs.step_values) AS x WHERE (x->>'ord')::int = st.ord
  ) v ON TRUE
  UNION ALL
  SELECT cs.run_seq, 1000, cs.run_label, 'Baseline',
         ROUND(CASE (SELECT metric FROM peak_metric) WHEN 'cuda' THEN cs.cuda_best ELSE cs.ram_best END, 2)
  FROM cfg_series cs
  UNION ALL
  SELECT cs.run_seq, 1001, cs.run_label, CONCAT('Release (', cfg.rel_branch, ')'),
         ROUND(CASE (SELECT metric FROM peak_metric) WHEN 'cuda' THEN cfg.cuda_rel ELSE cfg.ram_rel END, 2)
  FROM cfg_series cs CROSS JOIN cfg
  WHERE cfg.rt_rel IS NOT NULL
) t
ORDER BY run_seq, o
