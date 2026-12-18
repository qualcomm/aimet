-- Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
-- SPDX-License-Identifier: BSD-3-Clause

-- Metabase SQL snippet "genailab_regression_board". It continues the WITH list
-- after the scored CTE (the "GenAI Lab regression: scored" question), so a question
-- puts it right after that CTE and a comma, and then selects from
-- board_status (see README.md). Comments here must not contain double curly
-- braces: Metabase expands them even inside comments.
--
-- board_status has two rows per config on the board, one per mode ('best' and
-- 'release'): its latest develop run, scored against that mode's baseline,
-- with its status. A config is Regressed when runtime, a memory peak or an
-- accuracy metric got worse past its floors. A question that shows one comparison filters on mode. A
-- config that missed its cadence's latest run is Missing for 2 runs, then
-- retired (dropped).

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
  SELECT l.*, m.mode,
    lr.latest_seq - l.run_seq                                  AS missed_runs,
    m.mode = 'release' AND l.rt_rel IS NOT NULL                AS vs_release,
    m.mode = 'release' AND l.rt_rel IS NULL                    AS release_fallback
  FROM last_row l
  JOIN latest_run lr USING (cadence, variant)
  CROSS JOIN (VALUES ('best'), ('release')) AS m(mode)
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
      OR p.missed_runs = 0 AND p.release_fallback                AS provisional,
    -- Accuracy against the release falls back per metric, in the base question
    p.missed_runs = 0 AND CASE WHEN p.mode = 'release' THEN p.acc_worse_rel  ELSE p.acc_worse_best  END AS acc_worse,
    p.missed_runs = 0 AND CASE WHEN p.mode = 'release' THEN p.acc_better_rel ELSE p.acc_better_best END AS acc_better,
    CASE WHEN p.missed_runs = 0 THEN CASE WHEN p.mode = 'release' THEN p.acc_change_rel ELSE p.acc_change_best END END
                                                                 AS acc_change
  FROM picked p
),
status AS (
  SELECT b.*,
    CASE
      WHEN b.missed_runs > 0 THEN 'missing'
      WHEN NOT b.vs_release AND b.base_n = 0 THEN 'first'
      WHEN GREATEST(b.rt_delta, b.cuda_delta, b.ram_delta) > 0 OR b.acc_worse THEN 'regressed'
      WHEN LEAST(b.rt_delta, b.cuda_delta, b.ram_delta) < 0 OR b.acc_better THEN 'improved'
      ELSE 'ok'
    END AS status
  FROM board b
),
board_status AS (
  SELECT s.*,
    -- The Status counts column a row counts under, and the Status filter's values
    CASE WHEN s.status = 'missing' THEN 'missing'
         WHEN s.status = 'first' OR s.provisional THEN 'provisional'
         WHEN s.status = 'ok' THEN 'within_noise'
         ELSE s.status END                                       AS bucket,
    CASE s.status
      WHEN 'missing'   THEN '✕ Missing'
      WHEN 'regressed' THEN '▲ Regressed'
      WHEN 'improved'  THEN '▼ Improved'
      WHEN 'first'     THEN '○ First run'
      ELSE '✓ Within noise'
    END || CASE WHEN s.provisional THEN ' (provisional)' ELSE '' END AS status_label,
    CASE
      WHEN s.missed_runs > 0 THEN CONCAT('missed ', s.missed_runs, ' of the last 2 runs')
      WHEN s.vs_release THEN CONCAT(s.rel_branch, ' · ', to_char((s.rel_at)::timestamptz AT TIME ZONE 'UTC', 'YYYY-MM-DD'), ' · ', left(s.rel_sha, 7))
      WHEN s.base_n = 0 THEN 'none yet'
      WHEN s.base_n < 3 THEN CONCAT('median of ', s.base_n, ' earlier run', CASE WHEN s.base_n > 1 THEN 's' END)
      ELSE CONCAT('best 3-run median of ', s.base_n, ' runs since ', to_char((s.base_from)::timestamptz AT TIME ZONE 'UTC', 'YYYY-MM-DD'))
    END || CASE WHEN s.release_fallback AND s.missed_runs = 0 THEN ' (not in the last release)' ELSE '' END
                                                                 AS baseline_label
  FROM status s
)
