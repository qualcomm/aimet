-- Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
-- SPDX-License-Identifier: BSD-3-Clause

SELECT
       TO_CHAR(t.created_at, 'YYYY-MM-DD') AS "Date",

	   CONCAT(
		 CASE
	      WHEN jsonb_typeof(t.model_modifiers->'sequence_length') = 'array'
	      THEN array_to_string(ARRAY(SELECT jsonb_array_elements_text(t.model_modifiers->'sequence_length')), ',')
	      ELSE t.model_modifiers->>'sequence_length'
	     END,
		 '/',
		 (t.model_modifiers->>'context_length')::int
	   ) AS "SL/CL",

	   REPLACE(REPLACE(t.model_modifiers->>'image_size', ', ', '×'), ' ', '') AS "Image Size",

       COALESCE(
         NULLIF(
           array_to_string(ARRAY(SELECT jsonb_array_elements_text(t.model_modifiers->'adaptations')), ', '),
           ''
         ),
         '-'
       ) AS "Adaptations",

       -- Backbone precision tag (from torch row)
       CASE
         WHEN t.components->'backbone'->>'recipe_name' = 'RemoveQuantization'
           OR (SELECT bool_or(step->>'recipe_name' = 'RemoveQuantization')
               FROM jsonb_array_elements(COALESCE(t.components->'backbone'->'steps', '[]'::jsonb)) AS step)
         THEN '—'
         WHEN t.precision IS NULL OR t.precision = '{}'::jsonb
           OR t.precision->'blocks' IS NULL THEN '—'
         ELSE CONCAT(
           (SELECT string_agg(
             CONCAT(
               'W=', value->>'qtype',
               CASE
                 WHEN COALESCE(value->>'granularity', 'PCQ') <> 'PCQ'
                 THEN CONCAT('/', value->>'granularity',
                             '(', COALESCE(value->>'block_size', '?'), ')')
                 ELSE ''
               END,
               CASE
                 WHEN key <> 'default'
                 THEN CONCAT('[', key, ']')
                 ELSE ''
               END
             ),
             '  ' ORDER BY key
           ) FROM jsonb_each(t.precision->'blocks')),
           '  A=', COALESCE(t.precision->>'activations', '?'),
           '  KV=', COALESCE(t.precision->>'kv_cache', 'int8'),
           '  LM=', COALESCE(t.precision->'lm_head'->>'qtype', '?'),
           CASE
             WHEN COALESCE(t.precision->'lm_head'->>'granularity', 'PCQ') <> 'PCQ'
             THEN CONCAT('/', t.precision->'lm_head'->>'granularity',
                         '(', COALESCE(t.precision->'lm_head'->>'block_size', '?'), ')')
             ELSE ''
           END
         )
       END AS "Backbone Precision",

       -- Visual precision tag (from torch row)
       CASE
         WHEN t.components->'visual' IS NULL THEN '—'
         WHEN t.components->'visual'->>'recipe_name' = 'RemoveQuantization' THEN '—'
         WHEN t.precision->'visual' IS NOT NULL
         THEN CONCAT(
           'W=', COALESCE(t.precision->'visual'->'weight'->>'qtype', '?'),
           CASE
             WHEN COALESCE(t.precision->'visual'->'weight'->>'granularity', 'PCQ') <> 'PCQ'
             THEN CONCAT('/', t.precision->'visual'->'weight'->>'granularity',
                         '(', COALESCE(t.precision->'visual'->'weight'->>'block_size', '?'), ')')
             ELSE ''
           END,
           '  A=', COALESCE(t.precision->'visual'->>'activations', '?')
         )
         ELSE 'default'
       END AS "Visual Precision",

       -- Backbone recipe pipeline: Torch → ONNX
       CONCAT(
         -- Torch backbone
         CASE
           WHEN t.components->'backbone'->>'recipe_name' = 'RemoveQuantization' THEN 'FP'
           WHEN t.components->'backbone'->'steps' IS NOT NULL THEN
             (SELECT string_agg(
               CONCAT(
                 step->>'recipe_name',
                 CASE WHEN step->>'blocks' IS NOT NULL
                      THEN CONCAT('[', step->>'blocks', ']') ELSE '' END
               ),
               ' → ' ORDER BY ord
             ) FROM jsonb_array_elements(t.components->'backbone'->'steps')
                    WITH ORDINALITY AS s(step, ord))
           ELSE t.components->'backbone'->>'recipe_name'
         END,
         ' → ',
         -- ONNX backbone
         CASE
           WHEN o.components->'backbone'->>'recipe_name' = 'RemoveQuantization' THEN 'FP'
           WHEN o.components->'backbone'->'steps' IS NOT NULL THEN
             (SELECT string_agg(
               CONCAT(
                 step->>'recipe_name',
                 CASE WHEN step->>'blocks' IS NOT NULL
                      THEN CONCAT('[', step->>'blocks', ']') ELSE '' END
               ),
               ' → ' ORDER BY ord
             ) FROM jsonb_array_elements(o.components->'backbone'->'steps')
                    WITH ORDINALITY AS s(step, ord))
           ELSE o.components->'backbone'->>'recipe_name'
         END
       ) AS "Backbone Recipe (Torch → ONNX)",

       -- Visual recipe (from torch row — ONNX eval doesn't re-quantize visual)
       CASE
         WHEN t.components->'visual' IS NULL THEN '—'
         WHEN t.components->'visual'->>'recipe_name' = 'RemoveQuantization' THEN '—'
         WHEN t.components->'visual'->'steps' IS NOT NULL THEN
           (SELECT string_agg(step->>'recipe_name', ' → ' ORDER BY ord)
            FROM jsonb_array_elements(t.components->'visual'->'steps')
                 WITH ORDINALITY AS s(step, ord))
         ELSE t.components->'visual'->>'recipe_name'
       END AS "Visual Recipe",

       -- Analysis pass (ONNX-only, so taken from the ONNX row)
       COALESCE(o.analysis->>'name', '—')              AS "Analyses",

       -- Accuracy columns: torch results
       ROUND((t.accuracy_results->'PPL'->>'result')::numeric, 2)      AS "Torch PPL",
       ROUND((t.accuracy_results->'MMMU'->>'result')::numeric, 4)     AS "Torch MMMU",
       ROUND((t.accuracy_results->'MMLU'->>'result')::numeric, 4) AS "Torch MMLU",

       -- Accuracy columns: ONNX results
       ROUND((o.accuracy_results->'PPL'->>'result')::numeric, 2)      AS "ONNX PPL",
       ROUND((o.accuracy_results->'MMMU'->>'result')::numeric, 4)     AS "ONNX MMMU",
       ROUND((o.accuracy_results->'MMLU'->>'result')::numeric, 4) AS "ONNX MMLU",

       -- Delta columns (ONNX - Torch)
       ROUND(
         (o.accuracy_results->'PPL'->>'result')::numeric
         - (t.accuracy_results->'PPL'->>'result')::numeric,
         2
       ) AS "PPL Delta",

       -- Backbone recipe details: Torch → ONNX
       CONCAT(
         -- Torch detail
         CASE
           WHEN t.components->'backbone'->'steps' IS NOT NULL THEN
             (SELECT string_agg(
               CONCAT(
                 step->>'recipe_name',
                 CASE WHEN step->>'blocks' IS NOT NULL
                      THEN CONCAT('[', step->>'blocks', ']') ELSE '' END,
                 '(',
                 CASE
                   WHEN step->>'dataset_name' = 'Interleaved'
                     AND step->'dataset_kwargs'->'source_datasets' IS NOT NULL
                   THEN (SELECT string_agg(
                           CONCAT(sd->>'name', COALESCE(':' || NULLIF(sd->>'split', ''), '')),
                           '+' ORDER BY ord2)
                         FROM jsonb_array_elements(step->'dataset_kwargs'->'source_datasets')
                              WITH ORDINALITY AS s2(sd, ord2))
                   ELSE CONCAT(
                     COALESCE(step->>'dataset_name', ''),
                     COALESCE(':' || NULLIF(step->'dataset_kwargs'->>'split', ''), '')
                   )
                 END,
                 COALESCE(
                   (SELECT ', ' || string_agg(CONCAT(kv.key, '=', kv.value #>> '{}'), ', ')
                    FROM jsonb_each(step->'recipe_kwargs') AS kv
                    WHERE step->'recipe_kwargs' IS NOT NULL
                          AND step->'recipe_kwargs' <> '{}'::jsonb),
                   ''
                 ),
                 ')'
               ),
               ' → ' ORDER BY ord
             ) FROM jsonb_array_elements(t.components->'backbone'->'steps')
                    WITH ORDINALITY AS s(step, ord))
           ELSE
             CONCAT(
               t.components->'backbone'->>'recipe_name', '(',
               COALESCE(t.components->'backbone'->>'dataset_name', ''),
               COALESCE(':' || NULLIF(t.components->'backbone'->'dataset_kwargs'->>'split', ''), ''),
               COALESCE(
                 (SELECT ', ' || string_agg(CONCAT(kv.key, '=', kv.value #>> '{}'), ', ')
                  FROM jsonb_each(t.components->'backbone'->'recipe_kwargs') AS kv
                  WHERE t.components->'backbone'->'recipe_kwargs' IS NOT NULL
                        AND t.components->'backbone'->'recipe_kwargs' <> '{}'::jsonb),
                 ''
               ),
               ')'
             )
         END,
         ' → ',
         -- ONNX detail
         CASE
           WHEN o.components->'backbone'->'steps' IS NOT NULL THEN
             (SELECT string_agg(
               CONCAT(
                 step->>'recipe_name',
                 CASE WHEN step->>'blocks' IS NOT NULL
                      THEN CONCAT('[', step->>'blocks', ']') ELSE '' END,
                 '(',
                 CASE
                   WHEN step->>'dataset_name' = 'Interleaved'
                     AND step->'dataset_kwargs'->'source_datasets' IS NOT NULL
                   THEN (SELECT string_agg(
                           CONCAT(sd->>'name', COALESCE(':' || NULLIF(sd->>'split', ''), '')),
                           '+' ORDER BY ord2)
                         FROM jsonb_array_elements(step->'dataset_kwargs'->'source_datasets')
                              WITH ORDINALITY AS s2(sd, ord2))
                   ELSE CONCAT(
                     COALESCE(step->>'dataset_name', ''),
                     COALESCE(':' || NULLIF(step->'dataset_kwargs'->>'split', ''), '')
                   )
                 END,
                 COALESCE(
                   (SELECT ', ' || string_agg(CONCAT(kv.key, '=', kv.value #>> '{}'), ', ')
                    FROM jsonb_each(step->'recipe_kwargs') AS kv
                    WHERE step->'recipe_kwargs' IS NOT NULL
                          AND step->'recipe_kwargs' <> '{}'::jsonb),
                   ''
                 ),
                 ')'
               ),
               ' → ' ORDER BY ord
             ) FROM jsonb_array_elements(o.components->'backbone'->'steps')
                    WITH ORDINALITY AS s(step, ord))
           ELSE
             CONCAT(
               o.components->'backbone'->>'recipe_name', '(',
               COALESCE(o.components->'backbone'->>'dataset_name', ''),
               COALESCE(':' || NULLIF(o.components->'backbone'->'dataset_kwargs'->>'split', ''), ''),
               COALESCE(
                 (SELECT ', ' || string_agg(CONCAT(kv.key, '=', kv.value #>> '{}'), ', ')
                  FROM jsonb_each(o.components->'backbone'->'recipe_kwargs') AS kv
                  WHERE o.components->'backbone'->'recipe_kwargs' IS NOT NULL
                        AND o.components->'backbone'->'recipe_kwargs' <> '{}'::jsonb),
                 ''
               ),
               ')'
             )
         END
       ) AS "Backbone Recipe Details (Torch → ONNX)",

       -- Visual recipe details (torch only)
       CASE
         WHEN t.components->'visual' IS NULL THEN '—'
         WHEN t.components->'visual'->'steps' IS NOT NULL THEN
           (SELECT string_agg(
             CONCAT(
               step->>'recipe_name', '(',
               CASE
                 WHEN step->>'dataset_name' = 'Interleaved'
                   AND step->'dataset_kwargs'->'source_datasets' IS NOT NULL
                 THEN (SELECT string_agg(
                         CONCAT(sd->>'name', COALESCE(':' || NULLIF(sd->>'split', ''), '')),
                         '+' ORDER BY ord2)
                       FROM jsonb_array_elements(step->'dataset_kwargs'->'source_datasets')
                            WITH ORDINALITY AS s2(sd, ord2))
                 ELSE CONCAT(
                   COALESCE(step->>'dataset_name', ''),
                   COALESCE(':' || NULLIF(step->'dataset_kwargs'->>'split', ''), '')
                 )
               END,
               ')'
             ),
             ' → ' ORDER BY ord
           ) FROM jsonb_array_elements(t.components->'visual'->'steps')
                  WITH ORDINALITY AS s(step, ord))
         ELSE
           CONCAT(
             t.components->'visual'->>'recipe_name', '(',
             COALESCE(t.components->'visual'->>'dataset_name', ''),
             COALESCE(':' || NULLIF(t.components->'visual'->'dataset_kwargs'->>'split', ''), ''),
             COALESCE(
               (SELECT ', ' || string_agg(CONCAT(kv.key, '=', kv.value #>> '{}'), ', ')
                FROM jsonb_each(t.components->'visual'->'recipe_kwargs') AS kv
                WHERE t.components->'visual'->'recipe_kwargs' IS NOT NULL
                      AND t.components->'visual'->'recipe_kwargs' <> '{}'::jsonb),
               ''
             ),
             ')'
           )
       END AS "Visual Recipe Details",

       COALESCE(t.model_modifiers->>'dtype', 'float32') AS "Dtype",

       -- Resource utilization
       ROUND((t.components->'backbone'->'resource_utilization'->>'elapsed_ms')::numeric / 60000, 1) AS "Torch Backbone (min)",
       ROUND((t.components->'visual'->'resource_utilization'->>'elapsed_ms')::numeric / 60000, 1)   AS "Torch Visual (min)",
       ROUND((o.components->'backbone'->'resource_utilization'->>'elapsed_ms')::numeric / 60000, 1) AS "ONNX Backbone (min)",
       (o.components->'backbone'->'resource_utilization'->>'cuda_peak_mb')::numeric AS "ONNX GPU Peak (MB)",

       -- Flags metrics computed under a non-default scoring version (SCORING_VERSION)
       NULLIF(
         (SELECT string_agg(CONCAT(m.key, '=v', COALESCE((m.value->>'scoring_version')::int, 1)), ', ')
          FROM jsonb_each(t.accuracy_results) AS m
          WHERE COALESCE((m.value->>'scoring_version')::int, 1) <> 1),
         ''
       ) AS "Torch Scoring Versions",
       NULLIF(
         (SELECT string_agg(CONCAT(m.key, '=v', COALESCE((m.value->>'scoring_version')::int, 1)), ', ')
          FROM jsonb_each(o.accuracy_results) AS m
          WHERE COALESCE((m.value->>'scoring_version')::int, 1) <> 1),
         ''
       ) AS "ONNX Scoring Versions",

       -- Environment columns (from torch row)
       t.environment->>'actor'      AS "actor",
       t.environment->>'branch'     AS "branch",
       t.environment->'commit_sha'  AS "commit SHA",
       t.run_group                  AS "run_group",

	   -- Model export zip. "expired <date>" once the cleanup Lambda has
	   -- deleted it (the URL stays in the export column as a record).
	   CASE WHEN o.export_expired_at IS NULL THEN o.export
	        ELSE 'expired ' || TO_CHAR(o.export_expired_at, 'YYYY-MM-DD')
	   END AS "export",
	   -- Results zip (config, profiling data, analysis report; no model data).
	   -- NULL when the row has no export or predates the results bucket.
	   NULLIF(o.report, '')                   AS "report"

    FROM genai_laboratory t
    JOIN genai_laboratory o
      ON t.run_group = o.run_group
     AND t.environment->>'variant' = 'torch'
     AND o.environment->>'variant' = 'onnx'
    WHERE t.model_id = {{model_id}}
      [[AND t.model_modifiers->'adaptations' ? {{adaptation}}]]
      [[AND t.environment->>'actor' = {{actor}}]]
      [[AND t.environment->>'branch' = {{branch}}]]
    ORDER BY t.created_at DESC
