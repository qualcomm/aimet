-- Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
-- SPDX-License-Identifier: BSD-3-Clause

-- Metabase SQL snippet "genailab_regression_accuracy_trend": one accuracy
-- metric of the selected config over every run of its cadence, with its best
-- recent level and its last-release result. It is the final SELECT of the
-- accuracy_<metric>.sql questions, which put it after the
-- genailab_regression_config_runs snippet and a trend_metric CTE. That CTE has
-- one row with one column, metric. It returns no rows when the config has no
-- such metric, so the card can hide itself. A scoring_version change starts a
-- new series. Comments here must not contain double curly braces: Metabase
-- expands them even inside comments.

SELECT "Run", "Series", "Value"
FROM (
  SELECT t.run_seq, t.o, t."Run",
         t.series || CASE WHEN MIN(t.sv) OVER () <> MAX(t.sv) OVER ()
                          THEN ' (v' || COALESCE(t.sv, MAX(t.sv) OVER ()) || ')' ELSE '' END AS "Series",
         t."Value"
  FROM (
    SELECT cs.run_seq, x.o, cs.run_label AS "Run", x.series, (m.value->>'scoring_version')::int AS sv,
           ROUND((m.value->>x.field)::numeric, 3) AS "Value"
    FROM cfg_series cs
    CROSS JOIN LATERAL jsonb_array_elements(cs.accuracy) AS m(value)
    CROSS JOIN (VALUES (1, 'Value', 'value'), (2, 'Baseline', 'best')) AS x(o, series, field)
    WHERE m.value->>'metric' = (SELECT metric FROM trend_metric)
    UNION ALL
    SELECT cs.run_seq, 3, cs.run_label, CONCAT('Release (', cfg.rel_branch, ')'), (m.value->>'scoring_version')::int,
           ROUND((m.value->>'rel')::numeric, 3)
    FROM cfg_series cs
    CROSS JOIN cfg
    CROSS JOIN LATERAL jsonb_array_elements(cs.accuracy) AS m(value)
    WHERE m.value->>'metric' = (SELECT metric FROM trend_metric) AND m.value->>'rel' IS NOT NULL
    -- A run the config missed keeps its place, so the lines break there
    UNION ALL
    SELECT cs.run_seq, 1, cs.run_label, 'Value', NULL, NULL
    FROM cfg_series cs
    WHERE cs.missed
  ) t
) u
-- No rows at all when the config never reported this metric
WHERE EXISTS (SELECT 1 FROM cfg_series cs, jsonb_array_elements(cs.accuracy) AS m(value)
              WHERE m.value->>'metric' = (SELECT metric FROM trend_metric))
ORDER BY run_seq, "Series"
