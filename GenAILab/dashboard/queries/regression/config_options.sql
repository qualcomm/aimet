-- Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
-- SPDX-License-Identifier: BSD-3-Clause

-- Values for the Config dashboard filter (Dropdown list, From another model
-- or question): Config key supplies the value, Config the label. Lists every
-- config on the board, including Missing ones.

WITH scored AS (SELECT * FROM {{#SCORED_ID-genailab-regression-scored}} AS s),
dev AS (SELECT * FROM scored WHERE branch = 'develop'),
latest_run AS (SELECT cadence, variant, MAX(run_seq) AS latest_seq FROM dev GROUP BY cadence, variant),
last_row AS (SELECT DISTINCT ON (config_key) * FROM dev ORDER BY config_key, created_at DESC)
SELECT l.config_key AS "Config key", l.config_full_label AS "Config"
FROM last_row l JOIN latest_run lr USING (cadence, variant)
WHERE lr.latest_seq - l.run_seq <= 2
ORDER BY l.config_full_label
