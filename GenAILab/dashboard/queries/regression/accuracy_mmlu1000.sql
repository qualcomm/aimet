-- Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
-- SPDX-License-Identifier: BSD-3-Clause

-- MMLU1000 of the selected config over time, with its best recent level and its
-- last-release result: the genailab_regression_accuracy_trend snippet with
-- metric 'MMLU1000'. Saved as "MMLU1000". Visualization: Line; x = Run, series = Series,
-- y = Value. Series settings: Baseline dashed, Release dotted; replace missing
-- values with Nothing. Dashboard card setting: hide this card if there are no
-- results, so only the config's own metrics show.
--
-- Variable (text, required): config, a config key from the Config filter.

WITH scored AS (SELECT * FROM {{#SCORED_ID-genailab-regression-scored}} AS s),
{{snippet: genailab_regression_config_runs}},
trend_metric AS (SELECT 'MMLU1000' AS metric)
{{snippet: genailab_regression_accuracy_trend}}
