-- Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
-- SPDX-License-Identifier: BSD-3-Clause

-- Latest runs: one row per cadence and variant (a job), its latest develop
-- run, how many of its configs reported, and how its configs score, against
-- both the best recent level and the last release. The Aggregate tab's main
-- card; a click on a row opens the Framework tab for that job (README.md).
-- Conditional formatting: highlight the whole row when Run status contains "✕"
-- or "⚠".
--
-- A whole job that never reports (build failure, runner lost) shows up here as
-- Late, since its configs have no new rows to mark Missing.

WITH scored AS (SELECT * FROM {{#SCORED_ID-genailab-regression-scored}} AS s),
{{snippet: genailab_regression_board}},
runs AS (
  SELECT cadence, variant, run_id, MIN(created_at) AS started, MIN(commit_sha) AS commit_sha,
         MIN(run_url) AS run_url, MIN(gpu_name) AS gpu_name
  FROM dev GROUP BY cadence, variant, run_id
),
latest AS (
  SELECT DISTINCT ON (cadence, variant) * FROM runs ORDER BY cadence, variant, started DESC
),
-- Expected: every config not yet retired; reported: those in the latest run
counts AS (
  SELECT cadence, variant,
         COUNT(*) FILTER (WHERE mode = 'best' AND missed_runs = 0)                       AS reported,
         COUNT(*) FILTER (WHERE mode = 'best')                                           AS expected,
         COUNT(*) FILTER (WHERE mode = 'best' AND bucket = 'regressed')                  AS regressed,
         COUNT(*) FILTER (WHERE mode = 'best' AND bucket = 'improved')                   AS improved,
         COUNT(*) FILTER (WHERE mode = 'best' AND bucket = 'missing')                    AS missing,
         COUNT(*) FILTER (WHERE mode = 'best' AND bucket = 'within_noise')               AS within_noise,
         COUNT(*) FILTER (WHERE mode = 'best' AND bucket = 'provisional')                AS provisional,
         COUNT(*) FILTER (WHERE mode = 'release' AND bucket = 'regressed')               AS regressed_rel,
         COUNT(*) FILTER (WHERE mode = 'release' AND vs_release)                         AS in_release
  FROM board_status GROUP BY cadence, variant
)
SELECT
  l.cadence                                                  AS "Cadence",
  l.variant                                                  AS "Variant",
  to_char((l.started)::timestamptz AT TIME ZONE 'UTC', 'YYYY-MM-DD HH24:MI') AS "Started (UTC)",
  left(l.commit_sha, 7)                                      AS "Commit",
  CONCAT(c.reported, ' / ', c.expected)                      AS "Configs reported",
  CASE
    -- Nightly runs start at 09:00 UTC, weekly runs on Saturday at 01:00 UTC;
    -- a run is late once a day (week) and 6 hours have passed with no new run.
    WHEN now() - l.started > CASE l.cadence WHEN 'nightly' THEN INTERVAL '30 hours' ELSE INTERVAL '7 days 6 hours' END
      THEN '⚠ Late'
    WHEN c.reported < c.expected THEN CONCAT('✕ ', c.expected - c.reported, ' missing')
    ELSE '✓ All reported'
  END                                                        AS "Run status",
  c.regressed                                                AS "Regressed",
  c.improved                                                 AS "Improved",
  c.missing                                                  AS "Missing",
  c.within_noise                                             AS "Within noise",
  c.provisional                                              AS "Provisional",
  CASE WHEN c.in_release > 0 THEN c.regressed_rel END        AS "Regressed vs release",
  l.gpu_name                                                 AS "GPU",
  l.run_url                                                  AS "Run link"
FROM latest l
JOIN counts c USING (cadence, variant)
ORDER BY l.cadence, l.variant DESC
