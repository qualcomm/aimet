# AIMET GenAI Laboratory

AIMET's GenAI laboratory provides an easy way to evaluate large models against quantization techniques provided by both AIMET-ONNX and AIMET-Torch. Define your experiment in a YAML config and the framework handles model loading, quantization, evaluation, and optional ONNX export.

## Prerequisites

- Either AIMET-Torch or AIMET-ONNX
- HuggingFace transformers and datasets
- See `requirements.txt` for full list

## Setup

GenAI Lab is not shipped in the `aimet-onnx` / `aimet-torch` packages; run it from a clone of this repository.

```bash
git clone https://github.com/qualcomm/aimet.git && cd aimet
bash scripts/environment/setup_genai.sh --repo-dir "$PWD"
source .venv/bin/activate
```

The script creates a venv at `.venv`, installs the GenAI Lab requirements and AIMET from PyPI. To build AIMET
from source instead, pass `--skip-aimet` to `setup_genai.sh`, then after activating the venv run
`bash scripts/environment/build_aimet.sh --repo-dir "$PWD"`. See the usage notes at the top of each script for
all options.

Run all commands below from the repository root.

## Quick Start

```bash
# Run with Torch
python -m GenAILab --framework torch --config GenAILab/example_config.yaml

# Run with ONNX
python -m GenAILab --framework onnx --config GenAILab/example_config.yaml

# Run both Torch and ONNX sequentially
python -m GenAILab --framework both --config GenAILab/example_config.yaml
```

### Runner Options

```bash
# Cache control
python -m GenAILab --framework torch --config cfg.yaml \
    --fp-cache-dir /path/to/fp/cache       # Custom FP results cache directory
    --clear-fp-cache                        # Clear FP cache before running
    --model-cache-dir /path/to/model/cache  # Custom ONNX model cache directory
    --clear-model-cache                     # Clear model cache before running
    --force-export                          # Force re-export of all artifacts

# Custom output directories
python -m GenAILab --framework torch --config cfg.yaml \
    --export-dir /path/to/exports \
    --results-dir /path/to/results

# Remote execution via GitHub Actions
python -m GenAILab --framework torch --config cfg.yaml --online
python -m GenAILab --framework torch --config cfg.yaml --online --wait
python -m GenAILab --framework torch --config cfg.yaml --download <run_id>

# Forward cache flags to the online run (--clear-*-cache, --no-recipe-cache,
# --fail-fast; other runner flags are ignored with --online)
python -m GenAILab --framework onnx --config cfg.yaml --online --clear-recipe-cache
```

Every experiment in the config runs even if an earlier one fails; the run exits non-zero if any failed. For local debugging:

```bash
python -m GenAILab --framework onnx --config cfg.yaml \
    --fail-fast                             # Stop after the first failed experiment
    --pdb                                   # Drop into the debugger on failure
```

## Config File Format

Configs use YAML, and a single file can contain multiple experiments separated by `---`. The full schema — every field, accepted values, defaults, validation rules, and the list of currently-registered recipes/datasets/metrics/adaptations — is documented in [CONFIG.md](CONFIG.md).

## Publishing a recipe in the docs

The LLM recipe tables in the docs (`Docs/genai_guide/recipes.rst`) are built from
`Docs/genai_guide/data/llm_recipe_results.csv`. Each row links a config in `GenAILab/configs/recipes/`,
and its Weights, Acts and Recipe cells are rendered from that config. CI measures the numbers:

1. **Add the config** on your branch as `GenAILab/configs/recipes/<model>/<recipe>.yaml`. For a new
   model, also add it to `MODEL_TYPES` in `tests/unit/helpers/test_published_recipe_configs.py`.
2. **Start a collection run:** on that branch, run the GenAI Scorecard workflow with
   `run_mode = recipe_collection`. Every recipe is shown on both pages (ONNX and torch). The
   defaults measure what the CSV is missing or has stale numbers for:
   - every recipe on every page it has no row on yet;
   - every row whose config changed;
   - an FP32 baseline for each model that has none on a page.

   `models` and `variants` narrow the run, and `collect = all` re-measures every selected row on
   every selected page. Each item runs as its own GPU job, `max_parallel` at a time.
3. **Review the results PR:** the run opens "Recipe results for <branch>" against your branch, with
   the updated CSV and an old → new table. Merge it, then merge your branch.

   An item fails when its job failed, or when a metric its config lists came back missing or not
   finite. A failed item's row stays exactly as it was. The PR lists failed items first and its title
   counts them, and the run fails after opening the PR, so a failure is never silent. A failed item
   is still missing or stale, so the next collection run measures it again.

A unit test fails when a recipe has no CSV row, or when a row's numbers were measured on a different
version of its config, so a recipe can't reach develop without its numbers.

### Adding or retiring a metric

The measured columns are listed once, in `METRICS` (accuracy) and `RESOURCES` (recipe cost) in
`Docs/_ext/recipe_results.py`. The CSV, both tables and recipe collection all follow those lists.

- **Add a metric:** add a line to `METRICS` with its CSV column, header, decimals, width, and the
  metric's name as a config's `metrics` list names it. Then run
  `python scripts/all/update_recipe_results.py --sync-columns` to add the empty column to the CSV.
  Add the metric to the recipe configs that should report it. Their hashes change, so the next
  collection run re-measures them. A recipe whose config doesn't list the metric shows "—" for it.
- **Collect before showing:** give the line `shown=False`. The column is filled and stored but not
  shown, like RAM.
- **Retire a metric:** remove its line and run `--sync-columns` again, which drops its column.
- **Update the page text:** `Docs/genai_guide/recipes.rst` lists what the tables report.

## Artifacts and Caching

All artifacts are stored under `GenAILab/artifacts/` by default. Each directory can be overridden via CLI flags.

```
GenAILab/artifacts/
├── results/                   # Profiling output
│   ├── profiling_data.json    # Hierarchical results (model_type → entries)
│   └── profiling_data.csv     # Flat format for database ingestion
├── exports/                   # ONNX export output
│   └── {model_slug}_{timestamp}/
│       ├── config.yaml        # Copy of the input config
│       ├── backbone/
│       │   ├── model.onnx     # Exported ONNX model
│       │   ├── model.data     # External tensor data
│       │   └── model.encodings # Quantization encodings
│       ├── visual/            # (vision models only)
│       │   ├── model.onnx
│       │   └── model.data
│       ├── audio/             # (audio models only)
│       │   ├── model.onnx
│       │   └── model.data
│       └── embedding.pth      # (multi-modal only)
└── cache/
    ├── fp/                    # FP model output cache
    ├── recipe/                # Recipe chain checkpoint cache
    └── model/                 # ONNX model export cache
```

### Results

Each experiment appends to `profiling_data.json` and `profiling_data.csv` in the results directory. The JSON format is hierarchical (keyed by model type), while the CSV is a flat table with JSON-encoded columns suitable for PostgreSQL ingestion. Both files use file locking for process-safe concurrent writes.

Results include model configuration, precision settings, per-step resource utilization (GPU memory, elapsed time), metric scores, and environment metadata (CUDA version, GPU name, pip freeze, git SHA).

### Metric Versions & Reproducibility

Every recorded metric result carries a `scoring_version` alongside its `result` value (`EvaluationMetric.SCORING_VERSION`, threaded through `MetricResult`). This exists because a metric's *scoring semantics* — its prompt template, tokenization, dataset filtering, or aggregation — can change without its name changing. A `48.2` and a `27.4` on `MMMU` are meaningless to compare if they were computed under different scoring semantics; the version makes that explicit instead of silent.

- **Bump `SCORING_VERSION`** on a metric class whenever you change any of the above. Add a one-line changelog entry to the class docstring explaining what changed. [`tests/unit/helpers/test_metric_versions.py`](tests/unit/helpers/test_metric_versions.py) pins each versioned metric's scoring contract with a golden fingerprint — it will fail if you change scoring behavior without bumping the version, as a forcing function.
- **Absent `scoring_version` means version 1.** Results recorded before this field existed (or metrics that have never changed scoring semantics) are implicitly version 1 — no backfill needed.
- **`print_summary` gates comparability.** When a table would mix versions for the same metric, it prints `MMMU (MIXED VERSIONS!)` with a loud warning instead of rendering the numbers side by side as if they were comparable.

**Posted guidance — comparing vs. reproducing:**

- **Comparing a result to a new one:** only compare results with the *same* `scoring_version`. If your baseline was recorded under an older version, re-run *that baseline* under the current version — do not recompute the entire result history. Comparisons are pairwise and local; treat them that way.
- **Reproducing an old number exactly:** old-version results are archival, not regenerable from the current codebase — the old scoring implementation is not kept around once superseded (this repo intentionally does not carry multiple live scorers per metric). To get the exact old scoring code, find the commit before the `SCORING_VERSION` bump (check the metric's docstring changelog for context) and run from there.
- **Dataset drift caveat:** some datasets (e.g. `MMMU/MMMU` on HuggingFace) are not pinned to a fixed revision, so even re-running the same code and version is not guaranteed to reproduce a historical number byte-for-byte. `scoring_version` guards against comparing across different *scoring code*; it does not guard against upstream dataset changes.

### FP Cache

Caches full-precision model outputs (e.g., MMLU logits) so distance metrics can compare quantized vs. FP without re-running the FP model. Entries are stored as `.pt` files (torch tensors) keyed by a hash of the model configuration and metric name. The cache is loaded lazily on first access.

| Flag | Effect |
|------|--------|
| `--fp-cache-dir <path>` | Custom FP cache directory |
| `--clear-fp-cache` | Wipe cache before running |

### Recipe Cache

Caches intermediate quantization state after cacheable recipe steps (currently `SeqMSE` and `AdaScale`). The cache key is a Merkle chain hash: each step's hash extends the previous one, incorporating the recipe name, kwargs and dataset config. The chain starts from a base hash of:

- the model: ID, checkpoint revision, adaptations, context/sequence length, image size and audio frames;
- the precision config, and the content of any precomputed `encodings`;
- an environment hash covering the Python and quantsim config files of the AIMET packages in use (compiled extensions are left out, so clear the recipe cache after a C++/CUDA-only change), package versions (torch, transformers, onnxruntime, datasets, ...), the GenAI Lab code (`bench/` and `qai_hub_lm/`), and the GPU model.

This means shared recipe prefixes across different configs hit the same cache entry, while a change to any of the above misses. Editing configs, tests or docs keeps entries.

On a cache hit, the recipe chain skips already-computed steps and loads the saved checkpoint directly into the quantsim model. After each new cacheable step, the result is saved for future runs.

| Flag | Effect |
|------|--------|
| `--recipe-cache-dir <path>` | Custom recipe cache directory |
| `--no-recipe-cache` | Disable recipe caching entirely |
| `--clear-recipe-cache` | Wipe cache before running |

### Model Cache (ONNX)

Caches exported ONNX models so that repeated ONNX evaluation runs don't require re-export from Torch. The cache key is a hash of:

- the model: ID, checkpoint revision (so an upstream update re-exports), model class, adaptations with their kwargs, sequence/context length, image size, audio frames, dtype and opset;
- the versions of the packages the export uses (torch, transformers, onnx, onnxscript, ...);
- the GenAI Lab code (`bench/` and `qai_hub_lm/`).

AIMET is not part of the key, since the export runs no AIMET code, so AIMET changes keep cached exports.

| Flag | Effect |
|------|--------|
| `--model-cache-dir <path>` | Custom model cache directory |
| `--clear-model-cache` | Wipe cache before running |

## Architecture

```
GenAILab/
├── __main__.py                 # CLI entry point
├── CONFIG.md                   # Full config schema reference
├── bench/                      # The harness: config -> quantize -> evaluate -> report
│   ├── yaml_config_parser.py   # Config parsing and the plugin registry
│   ├── precision.py            # Precision configuration
│   ├── recipe_chain.py         # Multi-step recipe execution
│   ├── datasets.py             # Dataset implementations
│   ├── metrics.py              # Evaluation metrics
│   ├── eval_context.py         # FP/quant result caching
│   ├── profiler.py             # GPU profiling and result output
│   ├── summary.py              # Result tables
│   ├── model_cache.py          # Exported-ONNX cache
│   ├── fp_cache.py             # FP-output cache
│   ├── recipe_cache.py         # Recipe-chain checkpoint cache
│   ├── export.py               # Export utilities
│   ├── runner.py               # Runs each experiment in a config
│   ├── torch/                  # run_genai.py (torch experiment) + quant_recipes.py
│   └── onnx/                   # run_genai.py (ONNX experiment) + quant_recipes.py
├── qai_hub_lm/                 # The model layer
│   ├── schema/                 # Pydantic config schema (stdlib-only import island,
│   │                           #   rsync'd verbatim into AI Hub Models)
│   │   ├── components.py       # Component names, kinds, canonical order
│   │   ├── precision.py        # precision: section
│   │   ├── recipe.py           # recipe: section
│   │   └── dataset.py          # dataset: specs
│   ├── models/                 # Framework-agnostic model classes
│   │   ├── base.py             # LLM / VLM base classes, SimCollection
│   │   ├── components.py       # ComponentSpec registry (visual, audio)
│   │   ├── generator.py        # Generator / VLM_Generator inference
│   │   ├── gemma3.py, gemma4.py, qwen2_vl.py, qwen3_vl.py, qwen3_asr.py, ...
│   │   └── utils/              # Attention masks, KV-cache descriptors, RoPE, export
│   ├── backends/               # Per-framework quantsim construction
│   │   ├── torch/              # llm.py, vlm.py, generator_utils.py
│   │   └── onnx/               # llm.py, vlm.py, export_utils.py, generator_utils.py
│   ├── transforms/             # Model adaptations (SHA, exportable attention, MoE)
│   └── scoring/                # Autograded-prompt and Grace scoring
├── configs/                    # One config per file, each shared by torch and ONNX:
│   ├── acceptance/             #   pushes to develop and PRs
│   ├── regression/nightly/     #   the nightly regression suite
│   ├── regression/weekly/      #   the weekly regression suite
│   └── recipes/                #   the configs published in the LLM recipe docs (see below)
├── tests/unit/                 # Unit tests
└── dashboard/                  # Result dashboards
```

## How It Works

1. **Config Parsing**: YAML config is parsed into model class, precision, recipe steps, and metrics
2. **Model Instantiation**: Load the HuggingFace model, apply adaptations, wrap in QuantizationSimModel
3. **Precision Configuration**: Apply quantization bitwidths and granularity settings
4. **Recipe Application**: Execute recipe steps in order (e.g., SeqMSE then Calibration), with caching
5. **Evaluation**: Run specified metrics on the quantized model
6. **Export** (optional): Export to ONNX format
7. **ONNX Evaluation** (optional): Re-evaluate the exported ONNX model
8. **Results**: Write profiling data (JSON + CSV) for dashboard ingestion
