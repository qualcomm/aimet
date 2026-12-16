-- Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
-- SPDX-License-Identifier: BSD-3-Clause

-- Metabase SQL snippet "genailab_regression_board". It continues the WITH list
-- after the scored CTE (the "GenAI Lab regression: scored" question), so a question
-- puts it right after that CTE and a comma, and then selects from
-- board_status (see README.md). Comments here must not contain double curly
-- braces: Metabase expands them even inside comments.
--
-- board_status has one row per config on the board: its latest develop run,
-- scored against the baseline that the compare variable picks ('best' or
-- 'release'), with its status. A config that missed its cadence's latest run
-- is Missing for 2 runs, then retired (dropped).

dev AS (
  SELECT * FROM scored WHERE branch = 'develop'
),
latest_run AS (
  SELECT cadence, variant, MAX(run_seq) AS latest_seq
  FROM dev GROUP BY cadence, variant
),
last_row AS (
  SELECT DISTINCT ON (config_key) *
  FROM dev ORDER BY config_key, created_at DESC
),
picked AS (
  SELECT l.*,
    lr.latest_seq - l.run_seq                                  AS missed_runs,
    {{compare}} = 'release' AND l.rt_rel IS NOT NULL           AS vs_release,
    {{compare}} = 'release' AND l.rt_rel IS NULL               AS release_fallback
  FROM last_row l
  JOIN latest_run lr USING (cadence, variant)
  WHERE lr.latest_seq - l.run_seq <= 2
),
board AS (
  SELECT p.*,
    CASE WHEN p.vs_release THEN p.rt_rel     ELSE p.rt_best     END AS rt_base,
    CASE WHEN p.vs_release THEN p.cuda_rel   ELSE p.cuda_best   END AS cuda_base,
    CASE WHEN p.vs_release THEN p.ram_rel    ELSE p.ram_best    END AS ram_base,
    -- The change, kept only when it passes both noise floors
    CASE WHEN p.missed_runs = 0 AND (CASE WHEN p.vs_release THEN p.rt_sig_rel   ELSE p.rt_sig_best   END)
         THEN CASE WHEN p.vs_release THEN p.rt_d_rel   ELSE p.rt_d_best   END END AS rt_delta,
    CASE WHEN p.missed_runs = 0 AND (CASE WHEN p.vs_release THEN p.cuda_sig_rel ELSE p.cuda_sig_best END)
         THEN CASE WHEN p.vs_release THEN p.cuda_d_rel ELSE p.cuda_d_best END END AS cuda_delta,
    CASE WHEN p.missed_runs = 0 AND (CASE WHEN p.vs_release THEN p.ram_sig_rel  ELSE p.ram_sig_best  END)
         THEN CASE WHEN p.vs_release THEN p.ram_d_rel  ELSE p.ram_d_best  END END AS ram_delta,
    p.missed_runs = 0 AND NOT p.vs_release AND p.base_n BETWEEN 1 AND 2
      OR p.missed_runs = 0 AND p.release_fallback                AS provisional
  FROM picked p
),
board_status AS (
  SELECT b.*,
    CASE
      WHEN b.missed_runs > 0 THEN 'missing'
      WHEN NOT b.vs_release AND b.base_n = 0 THEN 'first'
      WHEN GREATEST(b.rt_delta, b.cuda_delta, b.ram_delta) > 0 THEN 'regressed'
      WHEN LEAST(b.rt_delta, b.cuda_delta, b.ram_delta) < 0 THEN 'improved'
      ELSE 'ok'
    END AS status
  FROM board b
)
