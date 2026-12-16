-- Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
-- SPDX-License-Identifier: BSD-3-Clause

-- Recipe runtime by step for the selected config. Visualization: Area,
-- stacked; x = Run, series = Step, y = Runtime (min); replace missing values
-- with Nothing, so a run with no result is a break.
--
-- Variable (text, required): config, a config key from the Config filter.

WITH scored AS (SELECT * FROM {{#SCORED_ID-genailab-regression-scored}} AS s),
{{snippet: genailab_regression_config_runs}}
SELECT
  cs.run_label                                   AS "Run",
  st.name                                        AS "Step",
  ROUND((v.sv->>'runtime_min')::numeric, 2)      AS "Runtime (min)"
FROM cfg_series cs
CROSS JOIN cfg
CROSS JOIN LATERAL jsonb_to_recordset(cfg.last_steps) AS st(ord int, name text)
LEFT JOIN LATERAL (
  SELECT x AS sv FROM jsonb_array_elements(cs.step_values) AS x WHERE (x->>'ord')::int = st.ord
) v ON TRUE
ORDER BY cs.run_seq, st.ord
