-- Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
-- SPDX-License-Identifier: BSD-3-Clause

-- Metabase question "GenAI Lab regression: scored", the board's base query.
-- Every regression board question wraps it as the CTE named scored by
-- referencing this saved question (see README.md). It is a question rather
-- than a snippet because a snippet can hold at most 10,000 characters.
-- Comments here must not contain double curly braces: Metabase expands them
-- even inside comments.
--
-- One row per regression config per run, for the regression runs on develop
-- (the board's history) and on release-* branches (the release comparison):
-- the config's identity and labels, its recipe runtime and memory peaks, its
-- accuracy metrics, and both baselines for each. See README.md in this
-- directory for the rules.

WITH params AS (
  -- Noise floors: a change counts only when it passes BOTH the relative and the
  -- absolute floor. Tuned on a month of real nightly data (README.md).
  SELECT 0.10::numeric AS rt_rel,   1.0::numeric AS rt_abs,    -- runtime: 10% and 1 minute
         0.05::numeric AS mem_rel,  1.0::numeric AS mem_abs,   -- CUDA/RAM peak: 5% and 1 GB
         INTERVAL '45 days' AS window_len
),

-- The accuracy metrics the board scores, which direction is better, and their
-- noise floors (a change must pass both). A metric not listed here is ignored.
metric_params (metric, higher_is_better, rel_floor, abs_floor) AS (
  VALUES ('PPL',      false, 0.01, 0.0),   -- 1%
         ('MMLU1000', true,  0.0,  1.5),   -- 1.5 points
         ('MMMU',     true,  0.0,  1.5),
         ('Grace',    true,  0.0,  3.0),
         ('WER',      false, 0.0,  0.5),
         ('CER',      false, 0.0,  0.5)
),

rows AS (
  SELECT
    g.created_at,
    g.environment->>'run_id'                         AS run_id,
    g.environment->>'run_url'                        AS run_url,
    g.environment->>'commit_sha'                     AS commit_sha,
    g.environment->>'branch'                         AS branch,
    g.environment->>'branch' LIKE 'release-%'        AS is_release,
    g.environment->>'variant'                        AS variant,
    g.environment->>'gpu_name'                       AS gpu_name,
    split_part(g.environment->>'run_mode', '_', 2)   AS cadence,
    g.model_id,
    g.model_modifiers,
    g.precision,
    g.components->'backbone'->'steps'                AS steps,
    g.accuracy_results
  FROM genai_laboratory g
  WHERE g.environment->>'run_mode' IN ('regression_nightly', 'regression_weekly')
    AND (g.environment->>'branch' = 'develop' OR g.environment->>'branch' LIKE 'release-%')
    -- Only complete runs: a dispatch can run a subset of the models
    AND g.environment->>'models' = 'all'
    AND jsonb_typeof(g.components->'backbone'->'steps') = 'array'
    -- FP baselines (a lone RemoveQuantization step) have no recipe to time
    AND NOT (jsonb_array_length(g.components->'backbone'->'steps') = 1
             AND g.components->'backbone'->'steps'->0->>'recipe_name' = 'RemoveQuantization')
    -- The torch job's secondary ONNX evaluation re-evaluates the torch exports;
    -- its rows share their run_group with a torch row
    AND NOT (g.environment->>'variant' = 'onnx'
             AND NULLIF(g.run_group, '') IS NOT NULL
             AND EXISTS (SELECT 1 FROM genai_laboratory t
                         WHERE t.run_group = g.run_group
                           AND t.environment->>'variant' = 'torch'))
),

measured AS (
  SELECT r.*,
    -- Everything that defines a config except its cadence. The recipe chain
    -- keeps each step's name, kwargs and dataset, not its measurements.
    jsonb_build_object(
      'model_id', r.model_id,
      'model_modifiers', r.model_modifiers
                         || jsonb_build_object('dtype', COALESCE(r.model_modifiers->>'dtype', 'float32')),
      'precision', r.precision,
      'steps', (SELECT jsonb_agg(jsonb_build_object(
                         'name', s->'recipe_name', 'kwargs', s->'recipe_kwargs',
                         'dataset', s->'dataset_name', 'dataset_kwargs', s->'dataset_kwargs')
                       ORDER BY ord)
                FROM jsonb_array_elements(r.steps) WITH ORDINALITY AS x(s, ord))
    ) AS identity,
    (SELECT SUM((s->'resource_utilization'->>'elapsed_ms')::numeric) / 60000
       FROM jsonb_array_elements(r.steps) s)                       AS runtime_min,
    (SELECT MAX((s->'resource_utilization'->>'cuda_peak_mb')::numeric) / 1024
       FROM jsonb_array_elements(r.steps) s)                       AS cuda_gb,
    (SELECT MAX((s->'resource_utilization'->>'cpu_peak_mb')::numeric) / 1024
       FROM jsonb_array_elements(r.steps) s)                       AS ram_gb,
    -- Per-step values, for the trend charts
    (SELECT jsonb_agg(jsonb_build_object(
               'ord', ord, 'name', s->>'recipe_name',
               'runtime_min', (s->'resource_utilization'->>'elapsed_ms')::numeric / 60000,
               'cuda_gb', (s->'resource_utilization'->>'cuda_peak_mb')::numeric / 1024,
               'ram_gb', (s->'resource_utilization'->>'cpu_peak_mb')::numeric / 1024)
             ORDER BY ord)
       FROM jsonb_array_elements(r.steps) WITH ORDINALITY AS x(s, ord)) AS step_values
  FROM rows r
),

keyed AS (
  SELECT m.*,
    md5(m.variant || '|' || m.identity::text)                        AS release_key,
    md5(m.cadence || '|' || m.variant || '|' || m.identity::text)    AS config_key
  FROM measured m
),

-- Each develop run of a cadence and variant, numbered in time order
dev_runs AS (
  SELECT run_id, cadence, variant, MIN(created_at) AS started, MIN(commit_sha) AS commit_sha,
         MIN(run_url) AS run_url,
         ROW_NUMBER() OVER (PARTITION BY cadence, variant ORDER BY MIN(created_at)) AS run_seq
  FROM keyed WHERE branch = 'develop'
  GROUP BY run_id, cadence, variant
),

-- Develop rows with their rolling medians of up to 3 runs (this run and the 2
-- before it). percentile_cont isn't a window function, so the median of 3 is
-- the sum minus the largest minus the smallest.
dev AS (
  SELECT k.*, d.run_seq,
    ROW_NUMBER() OVER w AS cfg_rn,
    CASE WHEN COUNT(*) OVER w3 = 3 THEN
      k.runtime_min + LAG(k.runtime_min, 1) OVER w + LAG(k.runtime_min, 2) OVER w
      - GREATEST(k.runtime_min, LAG(k.runtime_min, 1) OVER w, LAG(k.runtime_min, 2) OVER w)
      - LEAST(k.runtime_min, LAG(k.runtime_min, 1) OVER w, LAG(k.runtime_min, 2) OVER w) END AS rt_med3,
    CASE WHEN COUNT(*) OVER w3 = 3 THEN
      k.cuda_gb + LAG(k.cuda_gb, 1) OVER w + LAG(k.cuda_gb, 2) OVER w
      - GREATEST(k.cuda_gb, LAG(k.cuda_gb, 1) OVER w, LAG(k.cuda_gb, 2) OVER w)
      - LEAST(k.cuda_gb, LAG(k.cuda_gb, 1) OVER w, LAG(k.cuda_gb, 2) OVER w) END AS cuda_med3,
    CASE WHEN COUNT(*) OVER w3 = 3 THEN
      k.ram_gb + LAG(k.ram_gb, 1) OVER w + LAG(k.ram_gb, 2) OVER w
      - GREATEST(k.ram_gb, LAG(k.ram_gb, 1) OVER w, LAG(k.ram_gb, 2) OVER w)
      - LEAST(k.ram_gb, LAG(k.ram_gb, 1) OVER w, LAG(k.ram_gb, 2) OVER w) END AS ram_med3
  FROM keyed k
  JOIN dev_runs d USING (run_id, cadence, variant)
  WHERE k.branch = 'develop'
  WINDOW w  AS (PARTITION BY k.config_key ORDER BY k.created_at),
         w3 AS (PARTITION BY k.config_key ORDER BY k.created_at ROWS BETWEEN 2 PRECEDING AND CURRENT ROW)
),

-- Best recent level: the lowest rolling median among the config's earlier runs
-- in the window. With 1 or 2 earlier runs it is their median (the mean) and is
-- provisional; with none there is no baseline.
best AS (
  SELECT j.config_key, j.run_id, b.*
  FROM dev j
  CROSS JOIN params
  LEFT JOIN LATERAL (
    SELECT COUNT(*)          AS base_n,
           CASE WHEN COUNT(*) >= 3 THEN MIN(p.rt_med3)   ELSE AVG(p.runtime_min) END AS rt_best,
           CASE WHEN COUNT(*) >= 3 THEN MIN(p.cuda_med3) ELSE AVG(p.cuda_gb)     END AS cuda_best,
           CASE WHEN COUNT(*) >= 3 THEN MIN(p.ram_med3)  ELSE AVG(p.ram_gb)      END AS ram_best,
           MIN(p.created_at) AS base_from, MAX(p.created_at) AS base_to
    FROM dev p
    WHERE p.config_key = j.config_key
      AND p.cfg_rn < j.cfg_rn
      AND p.created_at >= j.created_at - params.window_len
  ) b ON TRUE
),

-- The latest release run: the release-* branch whose regression run is the
-- most recent, and that branch's latest row for each config
release_branch AS (
  SELECT branch FROM keyed WHERE is_release ORDER BY created_at DESC LIMIT 1
),
release AS (
  SELECT DISTINCT ON (release_key)
         release_key, branch AS rel_branch, created_at AS rel_at, commit_sha AS rel_sha,
         runtime_min AS rt_rel, cuda_gb AS cuda_rel, ram_gb AS ram_rel
  FROM keyed WHERE branch = (SELECT branch FROM release_branch)
  ORDER BY release_key, created_at DESC
),

-- Accuracy: one row per config, run and metric. A metric's series is its
-- config, name and scoring_version, so a scoring change starts a new series.
acc_long AS (
  SELECT k.config_key, k.release_key, k.run_id, k.branch, k.created_at,
         mp.metric, mp.higher_is_better, mp.rel_floor, mp.abs_floor,
         (k.accuracy_results->mp.metric->>'result')::numeric                   AS value,
         COALESCE((k.accuracy_results->mp.metric->>'scoring_version')::int, 1) AS scoring_version
  FROM keyed k
  JOIN metric_params mp ON jsonb_typeof(k.accuracy_results->mp.metric->'result') = 'number'
),
acc_dev AS (
  SELECT a.*,
    ROW_NUMBER() OVER w AS acc_rn,
    CASE WHEN COUNT(*) OVER w3 = 3 THEN
      a.value + LAG(a.value, 1) OVER w + LAG(a.value, 2) OVER w
      - GREATEST(a.value, LAG(a.value, 1) OVER w, LAG(a.value, 2) OVER w)
      - LEAST(a.value, LAG(a.value, 1) OVER w, LAG(a.value, 2) OVER w) END AS med3
  FROM acc_long a
  WHERE a.branch = 'develop'
  WINDOW w  AS (PARTITION BY a.config_key, a.metric, a.scoring_version ORDER BY a.created_at),
         w3 AS (PARTITION BY a.config_key, a.metric, a.scoring_version ORDER BY a.created_at
                ROWS BETWEEN 2 PRECEDING AND CURRENT ROW)
),
-- Best recent level, as for runtime, with "best" in the metric's direction
acc_best AS (
  SELECT j.*, b.base_n, b.best
  FROM acc_dev j
  CROSS JOIN params
  LEFT JOIN LATERAL (
    SELECT COUNT(*) AS base_n,
           CASE WHEN COUNT(*) >= 3 THEN CASE WHEN j.higher_is_better THEN MAX(p.med3) ELSE MIN(p.med3) END
                ELSE AVG(p.value) END AS best
    FROM acc_dev p
    WHERE p.config_key = j.config_key AND p.metric = j.metric AND p.scoring_version = j.scoring_version
      AND p.acc_rn < j.acc_rn
      AND p.created_at >= j.created_at - params.window_len
  ) b ON TRUE
),
acc_release AS (
  SELECT DISTINCT ON (release_key, metric, scoring_version) release_key, metric, scoring_version, value AS rel
  FROM acc_long WHERE branch = (SELECT branch FROM release_branch)
  ORDER BY release_key, metric, scoring_version, created_at DESC
),
-- Each change, signed so that worse is positive, and whether it passes both
-- floors. Against the release, a metric with no release result falls back to
-- its best recent level.
acc_scored AS (
  SELECT a.*, r.rel, COALESCE(r.rel, a.best) AS rel_or_best,
    CASE WHEN a.higher_is_better THEN -1 ELSE 1 END * (a.value - a.best)                    AS worse_best,
    CASE WHEN a.higher_is_better THEN -1 ELSE 1 END * (a.value - COALESCE(r.rel, a.best))   AS worse_rel,
    abs(a.value - a.best) >= a.abs_floor
      AND (a.rel_floor = 0 OR abs(a.value / NULLIF(a.best, 0) - 1) >= a.rel_floor)          AS sig_best,
    abs(a.value - COALESCE(r.rel, a.best)) >= a.abs_floor
      AND (a.rel_floor = 0 OR abs(a.value / NULLIF(COALESCE(r.rel, a.best), 0) - 1) >= a.rel_floor) AS sig_rel
  FROM acc_best a
  LEFT JOIN acc_release r USING (release_key, metric, scoring_version)
),
-- A change as text: relative for a metric with a relative floor (PPL), in
-- points for the percentage metrics
acc_text AS (
  SELECT s.*,
    CASE WHEN s.rel_floor > 0 THEN to_char((s.value / NULLIF(s.best, 0) - 1) * 100, 'FMSG990.0') || '%'
         ELSE to_char(s.value - s.best, 'FMSG990.0') || ' pts' END                      AS change_best,
    CASE WHEN s.rel_floor > 0 THEN to_char((s.value / NULLIF(s.rel_or_best, 0) - 1) * 100, 'FMSG990.0') || '%'
         ELSE to_char(s.value - s.rel_or_best, 'FMSG990.0') || ' pts' END               AS change_rel
  FROM acc_scored s
),
acc_summary AS (
  SELECT config_key, run_id,
    COALESCE(bool_or(sig_best AND worse_best > 0), false)                              AS acc_worse_best,
    COALESCE(bool_or(sig_best AND worse_best < 0), false)                              AS acc_better_best,
    COALESCE(bool_or(sig_rel AND worse_rel > 0), false)                                AS acc_worse_rel,
    COALESCE(bool_or(sig_rel AND worse_rel < 0), false)                                AS acc_better_rel,
    -- The metrics that moved, each marked ▲ worse or ▼ better, for colour rules
    string_agg(CASE WHEN sig_best THEN CASE WHEN worse_best > 0 THEN '▲ ' ELSE '▼ ' END || metric || ' ' || change_best END,
               ', ' ORDER BY metric)                                                    AS acc_change_best,
    string_agg(CASE WHEN sig_rel  THEN CASE WHEN worse_rel > 0 THEN '▲ ' ELSE '▼ ' END || metric || ' ' || change_rel END,
               ', ' ORDER BY metric)                                                    AS acc_change_rel,
    jsonb_agg(jsonb_build_object(
      'metric', metric, 'scoring_version', scoring_version, 'higher_is_better', higher_is_better,
      'value', value, 'best', best, 'base_n', base_n, 'rel', rel,
      'sig_best', COALESCE(sig_best, false), 'worse_best', worse_best, 'change_best', change_best,
      'sig_rel', COALESCE(sig_rel, false), 'worse_rel', worse_rel, 'change_rel', change_rel)
      ORDER BY metric)                                                                  AS accuracy
  FROM acc_text
  GROUP BY config_key, run_id
),

labelled AS (
  SELECT k.*,
    split_part(k.model_id, '/', -1)                                   AS model_short,
    CONCAT(k.model_modifiers->>'sequence_length', '/', k.model_modifiers->>'context_length') AS sl_cl,
    COALESCE(k.model_modifiers->>'dtype', 'float32')                  AS dtype,
    -- Compact precision tag, as in the LLM accuracy tables
    CONCAT(
      (SELECT string_agg(CONCAT('W=', value->>'qtype',
                CASE WHEN COALESCE(value->>'granularity', 'PCQ') <> 'PCQ'
                     THEN CONCAT('/', value->>'granularity', '(', COALESCE(value->>'block_size', '?'), ')')
                     ELSE '' END,
                CASE WHEN key <> 'default' THEN CONCAT('[', key, ']') ELSE '' END),
              ' ' ORDER BY key)
       FROM jsonb_each(COALESCE(k.precision->'blocks', '{}'::jsonb))),
      ' A=', COALESCE(k.precision->>'activations', '?'),
      ' KV=', COALESCE(k.precision->>'kv_cache', '?'),
      ' LM=', COALESCE(k.precision->'lm_head'->>'qtype', '?')
    )                                                                 AS precision_tag,
    (SELECT string_agg(s->>'recipe_name', ' → ' ORDER BY ord)
       FROM jsonb_array_elements(k.steps) WITH ORDINALITY AS x(s, ord)) AS recipe_pipeline,
    -- Recipe details (dataset:split and kwargs), as in the LLM accuracy tables
    (SELECT string_agg(CONCAT(
              s->>'recipe_name', '(',
              CONCAT_WS(', ',
                NULLIF(CASE WHEN s->>'dataset_name' = 'Interleaved' AND s->'dataset_kwargs'->'source_datasets' IS NOT NULL
                            THEN (SELECT string_agg(CONCAT(sd->>'name', COALESCE(':' || NULLIF(sd->>'split', ''), '')), '+' ORDER BY o2)
                                    FROM jsonb_array_elements(s->'dataset_kwargs'->'source_datasets') WITH ORDINALITY AS y(sd, o2))
                            ELSE CONCAT(COALESCE(s->>'dataset_name', ''), COALESCE(':' || NULLIF(s->'dataset_kwargs'->>'split', ''), ''))
                       END, ''),
                (SELECT string_agg(CONCAT(kv.key, '=', kv.value #>> '{}'), ', ' ORDER BY kv.key)
                   FROM jsonb_each(COALESCE(s->'recipe_kwargs', '{}'::jsonb)) AS kv)),
              ')'), ' → ' ORDER BY ord)
       FROM jsonb_array_elements(k.steps) WITH ORDINALITY AS x(s, ord)) AS recipe_details
  FROM keyed k
)

SELECT
  l.config_key, l.release_key, l.cadence, l.variant, l.branch, l.is_release,
  l.run_id, l.run_url, l.commit_sha, l.created_at, l.gpu_name,
  l.model_id, l.model_short, l.sl_cl, l.dtype, l.precision_tag, l.recipe_pipeline, l.recipe_details,
  CONCAT_WS(' · ', l.model_short, 'SL/CL ' || l.sl_cl, NULLIF(l.dtype, 'float32'), l.precision_tag) AS config_label,
  CONCAT_WS(' · ', l.cadence, l.variant, l.model_short, 'SL/CL ' || l.sl_cl, NULLIF(l.dtype, 'float32'),
            l.precision_tag, l.recipe_pipeline)                         AS config_full_label,
  l.step_values, l.runtime_min, l.cuda_gb, l.ram_gb,
  d.run_seq, d.cfg_rn,
  b.base_n, b.rt_best, b.cuda_best, b.ram_best, b.base_from, b.base_to,
  rel.rel_branch, rel.rel_at, rel.rel_sha, rel.rt_rel, rel.cuda_rel, rel.ram_rel,
  -- Relative change against each baseline, and whether it passes both floors
  l.runtime_min / NULLIF(b.rt_best, 0) - 1                          AS rt_d_best,
  l.cuda_gb / NULLIF(b.cuda_best, 0) - 1                            AS cuda_d_best,
  l.ram_gb / NULLIF(b.ram_best, 0) - 1                              AS ram_d_best,
  l.runtime_min / NULLIF(rel.rt_rel, 0) - 1                         AS rt_d_rel,
  l.cuda_gb / NULLIF(rel.cuda_rel, 0) - 1                           AS cuda_d_rel,
  l.ram_gb / NULLIF(rel.ram_rel, 0) - 1                             AS ram_d_rel,
  abs(l.runtime_min - b.rt_best) >= p.rt_abs AND abs(l.runtime_min / NULLIF(b.rt_best, 0) - 1) >= p.rt_rel     AS rt_sig_best,
  abs(l.cuda_gb - b.cuda_best) >= p.mem_abs AND abs(l.cuda_gb / NULLIF(b.cuda_best, 0) - 1) >= p.mem_rel       AS cuda_sig_best,
  abs(l.ram_gb - b.ram_best) >= p.mem_abs AND abs(l.ram_gb / NULLIF(b.ram_best, 0) - 1) >= p.mem_rel           AS ram_sig_best,
  abs(l.runtime_min - rel.rt_rel) >= p.rt_abs AND abs(l.runtime_min / NULLIF(rel.rt_rel, 0) - 1) >= p.rt_rel   AS rt_sig_rel,
  abs(l.cuda_gb - rel.cuda_rel) >= p.mem_abs AND abs(l.cuda_gb / NULLIF(rel.cuda_rel, 0) - 1) >= p.mem_rel     AS cuda_sig_rel,
  abs(l.ram_gb - rel.ram_rel) >= p.mem_abs AND abs(l.ram_gb / NULLIF(rel.ram_rel, 0) - 1) >= p.mem_rel         AS ram_sig_rel,
  -- Accuracy: per-metric detail (one object per metric), and whether any
  -- metric got worse or better past its floors, against each baseline
  acc.accuracy,
  COALESCE(acc.acc_worse_best, false) AS acc_worse_best, COALESCE(acc.acc_better_best, false) AS acc_better_best,
  COALESCE(acc.acc_worse_rel, false)  AS acc_worse_rel,  COALESCE(acc.acc_better_rel, false)  AS acc_better_rel,
  acc.acc_change_best, acc.acc_change_rel
FROM labelled l
CROSS JOIN params p
LEFT JOIN dev d     ON d.config_key = l.config_key AND d.run_id = l.run_id
LEFT JOIN best b    ON b.config_key = l.config_key AND b.run_id = l.run_id
LEFT JOIN release rel ON rel.release_key = l.release_key
LEFT JOIN acc_summary acc ON acc.config_key = l.config_key AND acc.run_id = l.run_id
