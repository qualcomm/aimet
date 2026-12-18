-- Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
-- SPDX-License-Identifier: BSD-3-Clause

-- Metabase SQL snippet "genailab_regression_config_runs". Like
-- genailab_regression_board, it continues the WITH list after the scored CTE.
-- It needs the config variable (a config key, from the Config filter).
-- Comments here must not contain double curly braces: Metabase expands them
-- even inside comments.
--
-- cfg_series has one row per develop run of the config's cadence and variant
-- since the config first ran, oldest first. A run the config has no result in
-- keeps its row with NULL measurements, so the trend charts break there
-- (series setting: replace missing values with Nothing).

cfg AS (
  SELECT cadence, variant, MIN(run_seq) AS first_seq,
         (array_agg(step_values ORDER BY created_at DESC))[1] AS last_steps,
         MAX(rt_rel) AS rt_rel, MAX(cuda_rel) AS cuda_rel, MAX(ram_rel) AS ram_rel,
         MAX(rel_branch) AS rel_branch
  FROM scored
  WHERE branch = 'develop' AND config_key = {{config}}
  GROUP BY cadence, variant
),
cfg_runs AS (
  SELECT s.run_id, s.run_seq, MIN(s.created_at) AS started, MIN(s.commit_sha) AS commit_sha,
         MIN(s.run_url) AS run_url
  FROM scored s
  JOIN cfg c ON s.cadence = c.cadence AND s.variant = c.variant
  WHERE s.branch = 'develop' AND s.run_seq >= c.first_seq
  GROUP BY s.run_id, s.run_seq
),
cfg_series AS (
  SELECT r.run_seq, r.started, r.commit_sha, r.run_url,
         to_char((r.started)::timestamptz AT TIME ZONE 'UTC', 'YYYY-MM-DD') AS run_label,
         s.config_key IS NULL AS missed,
         s.step_values, s.runtime_min, s.cuda_gb, s.ram_gb,
         s.base_n, s.rt_best, s.cuda_best, s.ram_best,
         s.rt_d_best, s.cuda_d_best, s.ram_d_best,
         s.rt_sig_best, s.cuda_sig_best, s.ram_sig_best, s.accuracy
  FROM cfg_runs r
  LEFT JOIN scored s ON s.run_id = r.run_id AND s.config_key = {{config}}
)
