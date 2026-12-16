-- Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
-- SPDX-License-Identifier: BSD-3-Clause

-- Latest runs: the latest develop run of each cadence and variant, how many of
-- its configs reported, and the latest release run. Conditional formatting:
-- highlight the whole row when Status contains "✕" or "⚠".
--
-- A whole job that never reports (build failure, runner lost) shows up here as
-- Late, since its configs have no new rows to mark Missing.

WITH scored AS (SELECT * FROM {{#SCORED_ID-genailab-regression-scored}} AS s),
dev AS (SELECT * FROM scored WHERE branch = 'develop'),
runs AS (
  SELECT cadence, variant, run_id, MIN(created_at) AS started, MIN(commit_sha) AS commit_sha,
         MIN(run_url) AS run_url
  FROM dev GROUP BY cadence, variant, run_id
),
latest AS (
  SELECT DISTINCT ON (cadence, variant) * FROM runs ORDER BY cadence, variant, started DESC
),
latest_seq AS (
  SELECT cadence, variant, MAX(run_seq) AS latest_seq FROM dev GROUP BY cadence, variant
),
-- Expected: every config not yet retired (it reported in one of the last 3 runs)
counts AS (
  SELECT c.cadence, c.variant,
         COUNT(*) FILTER (WHERE c.last_seq = s.latest_seq) AS reported, COUNT(*) AS expected
  FROM (SELECT config_key, cadence, variant, MAX(run_seq) AS last_seq FROM dev GROUP BY 1, 2, 3) c
  JOIN latest_seq s USING (cadence, variant)
  WHERE s.latest_seq - c.last_seq <= 2
  GROUP BY c.cadence, c.variant
),
release_rows AS (
  SELECT DISTINCT ON (release_key) * FROM scored
  WHERE branch = (SELECT branch FROM scored WHERE is_release ORDER BY created_at DESC LIMIT 1)
  ORDER BY release_key, created_at DESC
)
SELECT
  INITCAP(l.cadence)                                         AS "Run",
  l.variant                                                  AS "Variant",
  to_char((l.started)::timestamptz AT TIME ZONE 'UTC', 'YYYY-MM-DD HH24:MI')                   AS "Started (UTC)",
  left(l.commit_sha, 7)                                      AS "Commit",
  'develop'                                                  AS "Branch",
  CONCAT(c.reported, ' / ', c.expected)                      AS "Configs reported",
  CASE
    -- Nightly runs start at 09:00 UTC, weekly runs on Saturday at 01:00 UTC;
    -- a run is late once a day (week) and 6 hours have passed with no new run.
    WHEN now() - l.started > CASE l.cadence WHEN 'nightly' THEN INTERVAL '30 hours' ELSE INTERVAL '7 days 6 hours' END
      THEN '⚠ Late'
    WHEN c.reported < c.expected THEN CONCAT('✕ ', c.expected - c.reported, ' missing')
    ELSE '✓ All reported'
  END                                                        AS "Status",
  l.run_url                                                  AS "Run link"
FROM latest l
JOIN counts c USING (cadence, variant)
UNION ALL
SELECT
  'Release', 'both',
  to_char((MAX(created_at))::timestamptz AT TIME ZONE 'UTC', 'YYYY-MM-DD HH24:MI'),
  left(MAX(commit_sha), 7),
  MAX(branch),
  CONCAT(COUNT(*), ' configs'),
  '✓ Latest release',
  MAX(run_url)
FROM release_rows
HAVING COUNT(*) > 0
ORDER BY 1 DESC, 2
