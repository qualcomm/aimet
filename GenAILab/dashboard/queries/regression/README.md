# Regression board

A Metabase dashboard for the release czar. It shows whether any regression config got slower or used more memory, and whether anything is worse than in the last release. It covers the recipe runtime, CUDA peak and RAM peak of every config in `GenAILab/configs/{torch,onnx}_{nightly,weekly}.yaml`, and is built only from stock Metabase cards.

The design discussion, with the reasons behind each rule, is in the regression board design doc. This README covers what the SQL does and how to build the dashboard.

## What the board counts

**Rows.** A results row is on the board when all of these hold:
- `run_mode` is `regression_nightly` or `regression_weekly`;
- the branch is `develop` (the history) or `release-*` (the release comparison);
- `models` is `all`.

FP baselines are left out, because their only step is `RemoveQuantization` and there is no recipe to time. So are the torch job's secondary ONNX rows, which share a `run_group` with a torch row. Rows written before run modes were split say plain `regression`, so they never match.

**Config.** A config is defined by its cadence, variant, `model_id`, all its `model_modifiers` (with `dtype` defaulting to `float32`), its full `precision`, and its recipe chain (each step's name, kwargs and dataset). Changing any of these starts a new config. `config_key` hashes all of it; `release_key` hashes everything except the cadence, so a nightly config can find its result in a release run.

**Metrics.**

| Metric | Value |
|---|---|
| Recipe runtime | sum of the recipe steps' `elapsed_ms`, in minutes |
| CUDA peak | highest `cuda_peak_mb` over the steps, in GB |
| RAM peak | highest `cpu_peak_mb` (sampled host RSS) over the steps, in GB |

**Best recent level** (the default baseline). Compare the latest run with the lowest rolling median of up to 3 consecutive earlier runs, from the last 45 days. The latest run is never part of its own baseline.
- With 1 or 2 earlier runs, the baseline is their mean, and the row is marked provisional.
- With none, the row shows "First run".

**Last release.** Compare the latest run with the config's result in the latest release run. That's the latest row per config on the `release-*` branch with the newest regression run. A config with no result there falls back to its best recent level and is marked provisional.

**Noise floors.** A change counts only if it passes both its relative and its absolute floor:

| Metric | Relative | Absolute |
|---|---|---|
| Runtime | 10% | 1 minute |
| CUDA and RAM peaks | 5% | 1 GB |

The floors are in the `params` CTE at the top of `genailab_regression_scored.sql`.

They were tuned by replaying this rule night by night over a month of real nightly runs (Oct 27 to Nov 25, 2026, all on H100 80GB):
- **The first-guess floors (5% runtime, 2% memory)** coloured 44% of all cells.
- **These floors** gave about one one-night flag every four nights. Most of the cells they coloured on the last night were real changes: the torch Calibration RAM step of Nov 11, the ONNX SeqMSE speedup of Nov 24, and ONNX RAM steps.

Run-to-run noise is small, apart from occasional one-night runtime spikes of 15–30%. Most of the month's variation was real code changes.

**Missing and retired.** A config that has no row in the latest run of its cadence and variant is Missing. After 3 missed runs, it is retired and leaves the board. A whole job that never reports has no new rows at all, so it shows as Late in Latest runs.

## Files

| File | Metabase object | Notes |
|---|---|---|
| `genailab_regression_scored.sql` | Question "GenAI Lab regression: scored" | The base query: one row per config per run: identity, labels, measurements, both baselines, the changes and whether they pass the floors. A question, not a snippet, because a snippet can hold at most 10,000 characters |
| `snippets/genailab_regression_board.sql` | SQL snippet `genailab_regression_board` | Continues the WITH list: each config's latest develop run with its status (`board_status`). Uses the `compare` variable |
| `snippets/genailab_regression_config_runs.sql` | SQL snippet `genailab_regression_config_runs` | Continues the WITH list: one config's series over every run of its cadence (`cfg_series`). Uses the `config` variable |
| `snippets/genailab_regression_peak_memory.sql` | SQL snippet `genailab_regression_peak_memory` | The final SELECT of the two peak-memory questions: one config's CUDA or RAM peak by step, with its baselines. Reads the metric from the question's `peak_metric` CTE |
| `configs_vs_baseline.sql` | Question, Table | The main card |
| `status_counts.sql` | Question, used by 5 Number cards | |
| `latest_runs.sql` | Question, Table | |
| `config_options.sql` | Question | Supplies the Config filter's values |
| `trend_runtime_by_step.sql` | Question, Area (stacked) | |
| `trend_runtime.sql` | Question, Line | |
| `cuda_peak_memory.sql` | Question "CUDA peak", Line | `genailab_regression_peak_memory` with metric `cuda` |
| `ram_peak_memory.sql` | Question "RAM peak", Line | `genailab_regression_peak_memory` with metric `ram` |
| `runs_for_config.sql` | Question, Table | |

Questions start with `WITH scored AS (SELECT * FROM {{#SCORED_ID-genailab-regression-scored}} AS s),`, followed by the board or config-runs snippet; the two peak-memory questions then add a `peak_metric` CTE and the peak-memory snippet. Metabase inlines the saved base question there as a subquery. `SCORED_ID` stands for that question's ID, the only Metabase ID the files need; the snippets are referenced by name.

**Don't put double curly braces in SQL comments.** Metabase expands `{{...}}` even inside a comment, and a snippet reference expanded into a `--` line breaks the query.

## Building the dashboard

1. **Base question.** Create `genailab_regression_scored.sql` as a native SQL question on the GenAI Lab database, named "GenAI Lab regression: scored". Save it in the dashboard's collection, so everyone who can see the dashboard can see it. It has no variables. Note its ID: the number in its URL, `/question/<ID>-...`.
   - **Don't archive it, move it out of that collection, or recreate it.** Every card reads it, and a recreated question gets a new ID that the other questions would need.
2. **Snippets.** In the SQL editor's snippet sidebar, create the three snippets with exactly the names above. Paste each file's content.
3. **Questions.** Create each one as a native SQL question on the GenAI Lab database, pasting the file's content with `SCORED_ID` replaced by the base question's ID (for example `sed 's/SCORED_ID/123/' configs_vs_baseline.sql`). Set its variables to type Text:
   - `compare`: default `best`.
   - `cadence` and `variant`: no default. They sit inside `[[ ]]`, so they're optional.
   - `config`: required. For trying a question out, use any value from `config_options`.
4. **Dashboard filters.** All four are dashboard-level Text filters:

   | Filter | Wired to | Values |
   |---|---|---|
   | Cadence | configs table, number cards | `nightly`, `weekly` |
   | Variant | configs table, number cards | `torch`, `onnx` |
   | Compare against | configs table, number cards | `best` (Best recent level), `release` (Last release); default `best` |
   | Config | the 4 trend cards and Runs for config | Dropdown list, From another model or question: `config_options`. Value column `Config key`, label column `Config` |

   Don't wire Config to the configs table, or the table shrinks to one row.
5. **Cards, top to bottom:**
   - **Number cards:** five, each the `status_counts` question with a different Field to show. The fields are Missing, Regressed, Improved, Within noise, and On a provisional baseline.
   - **Latest runs.**
   - **Configs vs baseline.**
   - **A heading card** "Trend".
   - **The trend charts:** runtime by step, runtime vs baseline, CUDA peak, RAM peak.
   - **Runs for config.**
6. **Configs vs baseline:**
   - **Formatting:** set the three Δ columns to Percent.
   - **Click behaviour:** on the Config column, choose Update a dashboard filter → Config ← `Config key`. `Config key` can be hidden afterwards if the click still passes it; check that in Metabase.
   - **Conditional formatting:** single-colour rules, applied to the columns Runtime Δ, CUDA Δ and RAM Δ, in this order:
     1. ≥ 0.25: strong red
     2. \> 0: light red
     3. ≤ −0.25: strong blue
     4. < 0: light blue

     A Δ is only filled in when the change passes both floors, so these four rules are all the table needs.
   - **Missing rows:** a rule on Status, "contains ✕", that highlights the whole row.
7. **Latest runs:** a rule on Status that highlights the whole row when it contains "✕" or "⚠".
8. **Runs for config:**
   - the same four Δ rules as Configs vs baseline;
   - a whole-row rule for Runtime "contains ✕".
9. **Trend charts:**
   - **X axis:** `Run`. It's text, so a run the config missed keeps its place instead of being filled in by a date axis.
   - **Series:** in the series settings, set Replace missing values to Nothing, so a missed run is a break in the line. Baseline is dashed and Release is dotted.
   - **Runtime by step:** Stacking set to Stack.

## Known limits

- **Not yet checked in a live Metabase:**
  - that a hidden column can still be passed by a click;
  - that long Config and Recipe Details cells wrap or truncate sensibly.
- **Not yet checked against the live database.**
  - The SQL ran against a local Postgres 14 copy of the table, holding the same month of rows built the way the ingest Lambda writes them.
  - It ran with `created_at` as both `timestamp` and `timestamptz`.
  - Displayed times are converted to UTC.
- **RAM and document order:** RAM peaks are process RSS, and the documents of a config file run in one process, so a config's RAM can depend on the documents before it.
