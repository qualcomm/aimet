-- Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
-- SPDX-License-Identifier: BSD-3-Clause

-- Regressions per run: for every develop run in the last 30 days, how many of
-- its configs were worse than their best recent level at the time, in runtime,
-- memory or accuracy (past both noise floors, on a full baseline). A job that ran twice in a day shows its
-- last run of that day. Visualization: Bar, stacked; x = Run date,
-- series = Job, y = Regressed configs. No variables.

WITH scored AS (SELECT * FROM {{#SCORED_ID-genailab-regression-scored}} AS s),
runs AS (
  SELECT cadence, variant, run_id, MIN(created_at) AS started,
         COUNT(*) FILTER (WHERE base_n >= 3 AND (rt_sig_best AND rt_d_best > 0
                                              OR cuda_sig_best AND cuda_d_best > 0
                                              OR ram_sig_best AND ram_d_best > 0
                                              OR acc_worse_best)) AS regressed
  FROM scored
  WHERE branch = 'develop'
  GROUP BY cadence, variant, run_id
)
SELECT DISTINCT ON (1, 2)
  ((started)::timestamptz AT TIME ZONE 'UTC')::date                AS "Run date",
  CONCAT(cadence, ' · ', variant)                                  AS "Job",
  regressed                                                        AS "Regressed configs"
FROM runs
WHERE started >= now() - INTERVAL '30 days'
ORDER BY 1, 2, started DESC
