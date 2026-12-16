-- Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
-- SPDX-License-Identifier: BSD-3-Clause

-- CUDA peak by step for the selected config, with its baselines: the
-- genailab_regression_peak_memory snippet with metric 'cuda'. Saved as
-- "CUDA peak". Visualization: Line; x = Run, series = Series, y = Peak (GB).
-- Series settings: Baseline dashed, Release dotted; replace missing values with
-- Nothing.
--
-- Variables (text, required): config, a config key from the Config filter.

WITH scored AS (SELECT * FROM {{#SCORED_ID-genailab-regression-scored}} AS s),
{{snippet: genailab_regression_config_runs}},
peak_metric AS (SELECT 'cuda' AS metric)
{{snippet: genailab_regression_peak_memory}}
