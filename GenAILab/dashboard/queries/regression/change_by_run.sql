-- Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
-- SPDX-License-Identifier: BSD-3-Clause

-- Runtime change by run: each config's recipe runtime against its best recent
-- level at the time, for every develop run in the last 30 days, whether or not
-- the change passed the floors. When every line jumps on the same night, look
-- at the runner before the code. Visualization: Line; x = Run date, series =
-- Config, y = Runtime Δ (Percent); replace missing values with Nothing.
--
-- Variables (text): optional cadence and variant, wired to the same dashboard
-- filters as the configs table.

WITH scored AS (SELECT * FROM {{#SCORED_ID-genailab-regression-scored}} AS s)
SELECT
  ((created_at)::timestamptz AT TIME ZONE 'UTC')::date             AS "Run date",
  CONCAT_WS(' · ', config_label, recipe_pipeline)                  AS "Config",
  ROUND(rt_d_best, 4)                                              AS "Runtime Δ"
FROM scored
WHERE branch = 'develop'
  AND base_n > 0
  AND created_at >= now() - INTERVAL '30 days'
  [[AND cadence = {{cadence}}]]
  [[AND variant = {{variant}}]]
ORDER BY 1, 2
