-- Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
-- SPDX-License-Identifier: BSD-3-Clause

-- The five number cards: one row, one column per card. Each Number card shows
-- one column (Number visualization, Field to show). Provisional rows count only
-- under "On a provisional baseline", so a noisy short history never raises the
-- Regressed count.
--
-- Variables (text): compare, 'best' or 'release', default 'best'; optional
-- cadence and variant, wired to the same dashboard filters as the configs table.

WITH scored AS (SELECT * FROM {{#SCORED_ID-genailab-regression-scored}} AS s),
{{snippet: genailab_regression_board}}
SELECT
  COUNT(*) FILTER (WHERE status = 'missing')                        AS "Missing",
  COUNT(*) FILTER (WHERE status = 'regressed' AND NOT provisional)  AS "Regressed",
  COUNT(*) FILTER (WHERE status = 'improved' AND NOT provisional)   AS "Improved",
  COUNT(*) FILTER (WHERE status = 'ok' AND NOT provisional)         AS "Within noise",
  COUNT(*) FILTER (WHERE status = 'first' OR provisional)           AS "On a provisional baseline"
FROM board_status
WHERE TRUE
  [[AND cadence = {{cadence}}]]
  [[AND variant = {{variant}}]]
