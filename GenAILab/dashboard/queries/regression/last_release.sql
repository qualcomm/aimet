-- Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
-- SPDX-License-Identifier: BSD-3-Clause

-- Last release: the latest release run, how many configs it has a result for,
-- and how many board configs are worse than it now. A click opens the
-- Framework tab compared against this release, for every job (README.md).

WITH scored AS (SELECT * FROM {{#SCORED_ID-genailab-regression-scored}} AS s),
{{snippet: genailab_regression_board}},
release_rows AS (
  SELECT DISTINCT ON (release_key) * FROM scored
  WHERE branch = (SELECT branch FROM scored WHERE is_release ORDER BY created_at DESC LIMIT 1)
  ORDER BY release_key, created_at DESC
),
vs_release AS (
  SELECT COUNT(*) FILTER (WHERE bucket = 'regressed') AS regressed,
         COUNT(*) FILTER (WHERE vs_release)            AS compared,
         COUNT(*)                                      AS on_board
  FROM board_status WHERE mode = 'release'
)
SELECT
  MAX(r.branch)                                                             AS "Release",
  to_char((MAX(r.created_at))::timestamptz AT TIME ZONE 'UTC', 'YYYY-MM-DD HH24:MI') AS "Run (UTC)",
  left(MAX(r.commit_sha), 7)                                                AS "Commit",
  COUNT(*)                                                                  AS "Configs in release",
  MAX(v.compared) || ' / ' || MAX(v.on_board)                               AS "Board configs compared",
  MAX(v.regressed)                                                          AS "Regressed vs release",
  MAX(r.run_url)                                                            AS "Run link"
FROM release_rows r CROSS JOIN vs_release v
HAVING COUNT(*) > 0
