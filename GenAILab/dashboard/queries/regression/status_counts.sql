-- Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
-- SPDX-License-Identifier: BSD-3-Clause

-- Status counts: one row, one column per bucket. Provisional rows count only
-- under "On a provisional baseline", so a noisy short history never raises the
-- Regressed count. The Status filter's values are the same buckets.
--
-- Variables (text): compare, 'best' or 'release', default 'best'; optional
-- cadence and variant, wired to the same dashboard filters as the configs table.

WITH scored AS (SELECT * FROM {{#SCORED_ID-genailab-regression-scored}} AS s),
{{snippet: genailab_regression_board}}
SELECT
  COUNT(*) FILTER (WHERE bucket = 'missing')                        AS "Missing",
  COUNT(*) FILTER (WHERE bucket = 'regressed')                      AS "Regressed",
  COUNT(*) FILTER (WHERE bucket = 'improved')                       AS "Improved",
  COUNT(*) FILTER (WHERE bucket = 'within_noise')                   AS "Within noise",
  COUNT(*) FILTER (WHERE bucket = 'provisional')                    AS "On a provisional baseline"
FROM board_status
WHERE mode = {{compare}}
  [[AND cadence = {{cadence}}]]
  [[AND variant = {{variant}}]]
