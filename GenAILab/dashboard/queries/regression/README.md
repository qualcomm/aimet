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

**Accuracy.** Each accuracy metric of a config is scored the same way, against its own past: its best recent level (best in the metric's direction) and its last-release result. A change counts only if it passes both floors:

| Metric | Better | Relative | Absolute |
|---|---|---|---|
| PPL | lower | 1% | — |
| MMLU1000, MMMU | higher | — | 1.5 points |
| Grace | higher | — | 3 points |
| WER, CER | lower | — | 0.5 points |

- **The list is in the `metric_params` CTE** at the top of `genailab_regression_scored.sql`. A metric not listed there is ignored; to add one, add its row.
- **A metric's series is its config, its name and its `scoring_version`.** A scoring change starts a new series, with no baseline yet, instead of looking like a regression.
- **Against the last release,** a metric with no result there, or a different `scoring_version`, falls back to its best recent level and is marked provisional.
- **Status:** a config is Regressed when its runtime, a memory peak **or** an accuracy metric got worse past its floors, and Improved when one got better and none got worse. The Accuracy column says which metrics moved, each marked ▲ (worse) or ▼ (better); the Individual tab charts each metric.
- **The floors** were checked on the same month of real runs (below). PPL and MMLU1000 have history there; MMMU, Grace, WER and CER keep their first-guess floors until the regression suites have run them for a few weeks.

**Accuracy floors.** Accuracy barely moves from night to night, unlike runtime: over the same month, torch PPL was identical in every run of every config, ONNX PPL moved by at most 1%, and the FP rows never moved. Replaying the rule:
- **PPL at 1%** flagged 7 of 311 cells, with no one-night flags. All 7 were one real step: ONNX Qwen3-1.7B float16 AdaScale went up 1.0% on Nov 4 and stayed there until Nov 14. At 0.25%, one-night flags start.
- **MMLU1000 at 1.5 points** flagged none of its 18 cells (weekly runs only). At 0.5 points, 2 one-night flags.

**Missing and retired.** A config that has no row in the latest run of its cadence and variant is Missing. After 3 missed runs, it is retired and leaves the board. A whole job that never reports has no new rows at all, so it shows as Late in Latest runs.

**Two comparisons at once.** The board snippet scores every config against both baselines, so the Aggregate tab can show both without a Compare filter. The Framework tab's cards pick one with the Compare against filter.

## Files

| File | Metabase object | Tab | Notes |
|---|---|---|---|
| `genailab_regression_scored.sql` | Question "GenAI Lab regression: scored" | — | The base query: one row per config per run: identity, labels, measurements, both baselines, the changes and whether they pass the floors. A question, not a snippet, because a snippet can hold at most 10,000 characters |
| `snippets/genailab_regression_board.sql` | SQL snippet `genailab_regression_board` | — | Continues the WITH list: each config's latest develop run, scored against both baselines, one row per mode (`board_status`) |
| `snippets/genailab_regression_config_runs.sql` | SQL snippet `genailab_regression_config_runs` | — | Continues the WITH list: one config's series over every run of its cadence (`cfg_series`). Uses the `config` variable |
| `snippets/genailab_regression_accuracy_trend.sql` | SQL snippet `genailab_regression_accuracy_trend` | — | The final SELECT of the accuracy metric questions: one metric of the selected config over time, with its baselines. Reads the metric from the question's `trend_metric` CTE; returns no rows when the config has no such metric |
| `snippets/genailab_regression_peak_memory.sql` | SQL snippet `genailab_regression_peak_memory` | — | The final SELECT of the two peak-memory questions: one config's CUDA or RAM peak by step, with its baselines. Reads the metric from the question's `peak_metric` CTE |
| `latest_runs.sql` | Question "Latest runs", Table | Aggregate | One row per job, with its status counts against both baselines |
| `last_release.sql` | Question "Last release", Table | Aggregate | |
| `needs_attention.sql` | Question "Needs attention", Table | Aggregate | Every Missing or Regressed config, across all jobs |
| `regressions_per_run.sql` | Question "Regressions per run", Bar (stacked) | Aggregate | |
| `status_counts.sql` | Question "Status counts", Table | Framework | One row, a column per bucket |
| `configs_vs_baseline.sql` | Question "Configs vs baseline", Table | Framework | |
| `change_by_run.sql` | Question "Runtime change by run", Line | Framework | |
| `config_options.sql` | Question | — | Supplies the Config filter's values |
| `config_summary.sql` | Question "Config summary", Table | Individual | |
| `trend_runtime_by_step.sql` | Question, Area (stacked) | Individual | |
| `trend_runtime.sql` | Question, Line | Individual | |
| `cuda_peak_memory.sql` | Question "CUDA peak", Line | Individual | `genailab_regression_peak_memory` with metric `cuda` |
| `ram_peak_memory.sql` | Question "RAM peak", Line | Individual | `genailab_regression_peak_memory` with metric `ram` |
| `runs_for_config.sql` | Question, Table | Individual | |
| `accuracy_ppl.sql`, `accuracy_mmlu1000.sql`, `accuracy_mmmu.sql`, `accuracy_grace.sql` | Questions "PPL", "MMLU1000", "MMMU", "Grace", Line | Individual | `genailab_regression_accuracy_trend` with that metric. WER and CER are scored but have no chart yet |

Questions start with `WITH scored AS (SELECT * FROM {{#SCORED_ID-genailab-regression-scored}} AS s),`, followed by the board or config-runs snippet; the two peak-memory questions then add a `peak_metric` CTE and the peak-memory snippet, and the accuracy metric questions a `trend_metric` CTE and the accuracy-trend snippet. Metabase inlines the saved base question there as a subquery. `SCORED_ID` stands for that question's ID, the only Metabase ID the files need; the snippets are referenced by name.

**Don't put double curly braces in SQL comments.** Metabase expands `{{...}}` even inside a comment, and a snippet reference expanded into a `--` line breaks the query.

## Building the dashboard

The dashboard has three tabs, each a level of detail: **Aggregate** (one row per job), **Framework** (one job's configs) and **Individual** (one config's history). A click on a row opens the next tab with its filters set.

1. **Base question.** Create `genailab_regression_scored.sql` as a native SQL question on the GenAI Lab database, named "GenAI Lab regression: scored". Save it in the dashboard's collection, so everyone who can see the dashboard can see it. It has no variables. Note its ID: the number in its URL, `/question/<ID>-...`.
   - **Don't archive it, move it out of that collection, or recreate it.** Every card reads it, and a recreated question gets a new ID that the other questions would need.
2. **Snippets.** In the SQL editor's snippet sidebar, create the four snippets with exactly the names above. Paste each file's content.
3. **Questions.** Create each one as a native SQL question on the GenAI Lab database, pasting the file's content with `SCORED_ID` replaced by the base question's ID (for example `sed 's/SCORED_ID/123/' configs_vs_baseline.sql`). Set its variables to type Text:
   - `compare`: default `best`.
   - `cadence`, `variant` and `status`: no default. They sit inside `[[ ]]`, so they're optional.
   - `config`: required. For trying a question out, use any value from `config_options`.
4. **Dashboard filters.** All five are dashboard-level Text filters. A filter shows only on the tabs that have a card wired to it.

   | Filter | Wired to | Values |
   |---|---|---|
   | Cadence | Configs vs baseline, Status counts, Runtime change by run | `nightly`, `weekly` |
   | Variant | the same three | `torch`, `onnx` |
   | Compare against | Configs vs baseline, Status counts | `best` (Best recent level), `release` (Last release); default `best` |
   | Status | Configs vs baseline only | `missing`, `regressed`, `improved`, `within_noise`, `provisional` |
   | Config | Config summary, the 4 trend cards, Runs for config and the 4 accuracy cards | Dropdown list, From another model or question: `config_options`. Value column `Config key`, label column `Config` |

   Don't wire Config to the configs table, or the table shrinks to one row. Wire nothing on the Aggregate tab: it always shows every job.
5. **Cards, tab by tab:**
   - **Aggregate:** Latest runs, Last release, Needs attention, Regressions per run.
   - **Framework:** Status counts, Configs vs baseline, Runtime change by run.
   - **Individual:** Config summary, a heading card "Trend", the trend charts (runtime by step, runtime vs baseline, CUDA peak, RAM peak), a heading card "Accuracy", the 4 accuracy cards (PPL, MMLU1000, MMMU, Grace), Runs for config. On each accuracy card, turn on **Hide this card if there are no results**, so only the selected config's metrics show.
6. **Click behaviour.** Metabase sets click behaviour per column, so give each table's clickable columns the same destination. "Go to the X tab" below means: Go to a custom destination → Dashboard → this dashboard → tab X, passing the listed values. Filters you don't pass are reset to their defaults, so Status is cleared and Compare against goes back to `best` unless passed.
   - **Latest runs**, columns Cadence through Run status: go to the Framework tab, with Cadence ← `Cadence`, Variant ← `Variant`.
   - **Latest runs**, each count column: a URL destination, since a dashboard link can't pass a fixed value. For Regressed: `/dashboard/<dashboard>?tab=<framework-tab>&cadence={{Cadence}}&variant={{Variant}}&compare_against=best&status=regressed`. Improved, Missing, Within noise and Provisional differ only in `status` (`improved`, `missing`, `within_noise`, `provisional`). Regressed vs release uses `compare_against=release&status=regressed`. `<dashboard>` and `<framework-tab>` are the IDs and slugs in the dashboard's URL on that tab (for example `7` and `10-framework-view`).
   - **Last release**, every column: a URL destination, `/dashboard/<dashboard>?tab=<framework-tab>&compare_against=release`. It leaves Cadence and Variant empty, so it lists every job. On the Regressed vs release column, add `&status=regressed`.
   - **Needs attention**, columns Status through Recipe Pipeline: go to the Individual tab, with Config ← `Config key`, Cadence ← `Cadence`, Variant ← `Variant`.
   - **Configs vs baseline**, columns Status, Config and Recipe Pipeline: go to the Individual tab, with Config ← `Config key`, Cadence ← `Cadence`, Variant ← `Variant`, Compare against ← the Compare against filter. Passing Cadence and Variant keeps them set for the way back.
   - **Config summary**, columns Config and Recipe Pipeline: go to the Framework tab, with Cadence ← `Cadence`, Variant ← `Variant`, Compare against ← the Compare against filter.
   - **Hide** the `Config key` column in Configs vs baseline and Needs attention once the clicks are set: a hidden column can still be passed.
7. **Run links.** On every `Run`/`Run link` column: Display as Link, with Link text `Open run`, so the URL doesn't widen the table.
8. **Conditional formatting.**
   - **Δ columns** (Configs vs baseline, Needs attention, Runs for config): set the Runtime Δ, CUDA Δ and RAM Δ columns to Percent, and add single-colour rules, in this order:
     1. ≥ 0.25: strong red
     2. \> 0: light red
     3. ≤ −0.25: strong blue
     4. < 0: light blue

     A Δ is only filled in when the change passes both floors, so these four rules are all the tables need.
   - **Configs vs baseline:** a rule on Status, "contains ✕", that highlights the whole row.
   - **Accuracy columns** (Configs vs baseline, Needs attention, Config summary): "contains ▲" light red, then "contains ▼" light blue. A cell where one metric got worse and another better contains ▲, so it is red, as for the status.
   - **Latest runs:** a rule on Run status that highlights the whole row when it contains "✕" or "⚠"; a rule on Regressed and Missing, "> 0", light red.
   - **Runs for config:** a whole-row rule for Runtime "contains ✕".
9. **Charts.**
    - **Trend charts:** X axis `Run`. In the series settings, set Replace missing values to Nothing, so a missed run is a break in the line. Baseline is dashed and Release is dotted. Runtime by step: Stacking set to Stack.
    - **Accuracy cards:** X axis `Run`, series `Series`; replace missing values with Nothing. Baseline is dashed and Release is dotted. With two scoring versions, each gets its own Value and Baseline series.
    - **Runtime change by run:** Y axis Percent; replace missing values with Nothing. A goal line at 0.1 marks the runtime floor.
    - **Regressions per run:** Stacking set to Stack.

## Known limits

- **Not yet checked in a live Metabase:**
  - that a hidden column can still be passed by a click;
  - that long Config and Recipe Details cells wrap or truncate sensibly.
- **Public links:** the click destinations go to the dashboard's logged-in address, so they don't work on its public link.
- **Not yet checked against the live database.**
  - The SQL ran against a local Postgres 14 copy of the table, holding the same month of rows built the way the ingest Lambda writes them.
  - It ran with `created_at` as both `timestamp` and `timestamptz`.
  - Displayed times are converted to UTC.
- **RAM and document order:** RAM peaks are process RSS, and the documents of a config file run in one process, so a config's RAM can depend on the documents before it.
