# SFOR Reproduction Rewrite Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a clean, configuration-driven repository that can prepare assets, run every experiment from "On the Instability of Orthogonal LoRA in Continual Learning," and regenerate every paper table and figure from standardized new outputs.

**Architecture:** A typed configuration and experiment registry drive one continual-learning engine. Method strategies own only method-specific state and mathematical transformations; model/data adapters, metrics, provenance, and reporting are separate packages with explicit artifacts between them. Heavy ML dependencies are imported only by commands that need them so configuration validation, report-grid validation, and mathematical tests run without downloading a model.

**Tech Stack:** Python 3.10+, PyTorch, Transformers, PEFT, Datasets, Accelerate, Hydra/OmegaConf, NumPy, pandas/PyArrow, Matplotlib, rouge-score, pytest, Ruff, and mypy.

## Global Constraints

- This is a clean-room rewrite; do not import or copy runtime code, CSV files, plots, or hard-coded results from `my_first_research` or `我的首次研究`.
- Model weights, prepared datasets, checkpoints, `runs/`, and `reports/` are Git-ignored and are never downloaded implicitly.
- Paper seeds are exactly `42`, `2026`, and `38`; dataset split seed is exactly `42`.
- Paper LoRA defaults are rank 8, alpha 16, dropout 0.05, q_proj/v_proj targets, and no bias.
- Classification uses sample-level accuracy; TRACE uses numeric exact match, option accuracy, ROUGE-L F1, ROUGE-L F1, and class accuracy respectively.
- Mature SFOR starts at rank 8, is capped at rank 13, and records requested and actual growth independently.
- LLaMA-2-7B adaptive defaults are tau 0.93, k_min 4, max_k 20, growth 1; Qwen2.5-3B defaults are tau 0.95, k_min 4, max_k 32, growth 2.
- Effective batch size is 8; AdamW uses learning rate 1e-4, betas (0.9, 0.999), epsilon 1e-8, weight decay 0; scheduler length uses optimizer steps after accumulation.
- All report recipes reject missing cells; plots and tables consume only standardized outputs created by this repository.

---

### Task 1: Project Foundation and Typed Configuration

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `LICENSE`, `CITATION.cff`
- Create: `src/sfor_cl/__init__.py`, `src/sfor_cl/cli.py`
- Create: `src/sfor_cl/config/schema.py`, `src/sfor_cl/config/load.py`, `src/sfor_cl/config/validate.py`
- Create: `configs/config.yaml` and model, benchmark, method, trainer, evaluation, probe configs
- Test: `tests/unit/test_config.py`

**Interfaces:**
- Produces `RootConfig`, `validate_config(config) -> list[str]`, and `compose_config(overrides) -> RootConfig`.
- The CLI exposes `prepare`, `run`, `evaluate`, `report`, and `reproduce` subcommands and delays ML imports until dispatch.

- [ ] Write tests showing valid paper defaults, rejection of unknown keys, missing Mature-SFOR cap, invalid effective batch size, and unsupported task metrics.
- [ ] Run `python -m pytest tests/unit/test_config.py -q` and confirm failures because the package does not exist.
- [ ] Implement frozen/slot dataclass schemas, YAML/Hydra composition, cross-field validation, console scripts, and base configuration groups.
- [ ] Re-run the focused tests and then `python -m sfor_cl.cli --help`; both must exit successfully.
- [ ] Commit with `feat: add typed configuration foundation`.

### Task 2: Paper Experiment Registry and Dry-Run Expansion

**Files:**
- Create: `src/sfor_cl/runtime/experiments.py`, `src/sfor_cl/runtime/planner.py`
- Create: `configs/experiment/paper/*.yaml`, `configs/experiment/paper/all.yaml`
- Create: `docs/paper_map.md`
- Test: `tests/unit/test_experiment_registry.py`, `tests/smoke/test_paper_grid.py`

**Interfaces:**
- Produces `ExperimentCell`, `PaperArtifact`, `expand_recipe(name) -> tuple[ExperimentCell, ...]`, and `verify_coverage(cells) -> CoverageReport`.
- Every cell contains artifact IDs, model, benchmark, method, epochs/rank/order, and seed; it is serializable to JSON and a shell command.

- [ ] Write tests that all Tables 1-19 and Figures 1-9 map to recipes, all stochastic cells use the three paper seeds, and a removed cell causes a descriptive coverage failure.
- [ ] Run focused tests and confirm missing registry failures.
- [ ] Implement the declarative recipes and `reproduce --dry-run/--verify-only` expansion path without loading Transformers or Torch.
- [ ] Run the focused tests and print the complete grid to a temporary JSON file.
- [ ] Commit with `feat: define complete paper experiment grid`.

### Task 3: Locked Model and Dataset Acquisition

**Files:**
- Create: `model/README.md`, `model/manifest.yaml`, `model/download.py`, `model/verify.py`
- Create: `data/README.md`, `data/manifest.yaml`, `data/download.py`, `data/verify.py`
- Create: `src/sfor_cl/runtime/assets.py`, `src/sfor_cl/data/prepare.py`, `src/sfor_cl/data/formatters.py`
- Test: `tests/unit/test_asset_locks.py`, `tests/unit/test_data_selection.py`

**Interfaces:**
- Produces JSON lock records containing resolved revision, repository, relative files, sizes, and SHA-256 checksums.
- Produces deterministic dataset manifests containing fingerprints, row counts, selected indices, split seed, and formatter version.

- [ ] Write tests using temporary local fake snapshots for lock creation, checksum verification, corruption detection, deterministic sample selection, and token redaction.
- [ ] Confirm the tests fail because asset APIs are absent.
- [ ] Implement manifest parsing, resumable Hugging Face snapshot downloads, lock writing, offline verification, deterministic selection, and exact missing-asset commands.
- [ ] Run focused tests without network access and validate both YAML manifests.
- [ ] Commit with `feat: add locked model and dataset preparation`.

### Task 4: Subspace Mathematics and SFOR Update Rules

**Files:**
- Create: `src/sfor_cl/subspaces/projectors.py`, `src/sfor_cl/subspaces/statistics.py`
- Create: `src/sfor_cl/methods/base.py`, `src/sfor_cl/methods/sfor.py`, `src/sfor_cl/methods/mature_sfor.py`
- Test: `tests/unit/test_projectors.py`, `tests/unit/test_wrp.py`, `tests/unit/test_sobe.py`

**Interfaces:**
- Produces `energy_rank(singular_values, tau, k_min, max_k) -> int`, `null_projector(core)`, `project_right(matrix, projector)`, and `wrp_update(before, raw, projector)`.
- Produces bounded `RankEvent` records and `expand_lora_pair(A, B, requested, maximum, generator)` with zero forward interference and historical-B masks.

- [ ] Write small-matrix tests for projector symmetry/idempotence, energy rank clamping, projected residual orthogonality, WRP no-op behavior, bounded growth trajectories, SOBE orthogonality, and unchanged `B @ A` at expansion.
- [ ] Run each test module and confirm it fails for the intended missing symbol.
- [ ] Implement FP32 numerical kernels with finite-value and dimension validation, then implement SFOR and Mature-SFOR state transitions around those kernels.
- [ ] Run all three modules in FP32 and a simulated low-precision round trip.
- [ ] Commit with `feat: implement SFOR geometry and bounded SOBE`.

### Task 5: LoRA Integration and Baseline Strategies

**Files:**
- Create: `src/sfor_cl/models/factory.py`, `src/sfor_cl/models/adapters.py`, `src/sfor_cl/models/lora.py`
- Create: `src/sfor_cl/methods/seqft.py`, `ewc.py`, `base_svd.py`, `olora.py`, `sd_lora.py`, `registry.py`
- Test: `tests/unit/test_lora_adapter.py`, `tests/unit/test_methods.py`

**Interfaces:**
- Produces an architecture-neutral `LoraHandle` API for enumerating A/B pairs, replacing rank safely, applying trainability masks, and saving expanded metadata.
- Strategies implement the lifecycle hooks in the design spec; O-LoRA uses cumulative task blocks, EWC owns Fisher state, and Base SVD uses historical features only.

- [ ] Write tiny-module tests for q/v discovery, B freezing, historical-gradient masks, O-LoRA cumulative forward composition and penalty, EWC zero/nonzero penalties, and Base-SVD data-source enforcement.
- [ ] Confirm focused failures before implementation.
- [ ] Implement adapters and all seven method registrations, with Transformers/PEFT integration behind lazy imports.
- [ ] Run focused tests and method state-dict round trips.
- [ ] Commit with `feat: add LoRA adapters and continual baselines`.

### Task 6: Shared Continual Training and Provenance

**Files:**
- Create: `src/sfor_cl/training/engine.py`, `optimizer.py`, `scheduler.py`, `checkpoint.py`
- Create: `src/sfor_cl/runtime/manifest.py`, `src/sfor_cl/runtime/checksums.py`, `src/sfor_cl/probes/recorder.py`
- Create: `scripts/prepare.py`, `scripts/train.py`, `scripts/evaluate.py`, `scripts/report.py`, `scripts/reproduce.py`
- Test: `tests/unit/test_optimizer_steps.py`, `tests/integration/test_tiny_sequence.py`

**Interfaces:**
- Produces `optimizer_step_count(num_batches, epochs, accumulation)`, `ContinualEngine.run()`, atomic stage checkpoints, resumable run manifests, and versioned probe rows.
- Method hooks execute in a fixed documented order; WRP is called exactly once after every real optimizer step.

- [ ] Write tests for accumulation step counts, scheduler length, hook order, one-WRP-per-update, exact resume matching, and a two-task tiny causal-LM lifecycle.
- [ ] Confirm the focused failures.
- [ ] Implement the engine, atomic checkpoints, run IDs/config hashes, environment capture, checksums, probes, and thin script wrappers.
- [ ] Run unit and integration tests; inspect the temporary run tree for all required artifacts.
- [ ] Commit with `feat: add shared continual training engine`.

### Task 7: Evaluation Metrics and Score Matrices

**Files:**
- Create: `src/sfor_cl/evaluation/parsers.py`, `metrics.py`, `sequence.py`, `evaluator.py`
- Create: `docs/metrics.md`
- Test: `tests/unit/test_metrics.py`, `tests/unit/test_sequence_metrics.py`

**Interfaces:**
- Produces canonical label parsers, numeric-answer parsing, ScienceQA option parsing, ROUGE-L F1, `ScoreMatrix`, and `sequence_summary(R)` returning AA/BWT/FM.
- Evaluator writes raw prediction/reference JSONL plus `task_score_matrix.csv` and `summary.json`.

- [ ] Write edge-case tests for whitespace/case labels, invalid answers, signed/decimal/comma numbers, boxed GSM8K answers, ScienceQA choices, ROUGE-L, and the paper formulas.
- [ ] Confirm focused failures.
- [ ] Implement parsers and metrics with parse-failure counters and finite-score validation.
- [ ] Run focused tests and recompute a fixture summary from saved raw predictions.
- [ ] Commit with `feat: implement paper evaluation contracts`.

### Task 8: Reporting, Tables, and Figures 1-9

**Files:**
- Create: `src/sfor_cl/reporting/load.py`, `aggregate.py`, `tables.py`, `style.py`, `coverage.py`
- Create: `src/sfor_cl/reporting/figures/figure_01.py` through `figure_09.py`
- Create: `configs/report/*.yaml`, `plotting/README.md`, `plotting/plot.py`
- Test: `tests/unit/test_reporting.py`, `tests/integration/test_plots.py`

**Interfaces:**
- Produces `load_runs`, strict grid validation, seed mean/std aggregation, machine CSV and LaTeX tables, and deterministic PDF/PNG rendering functions.
- Each figure declares required columns, units, aggregation, axes, panels, and source recipes; no function accepts legacy paths.

- [ ] Write synthetic-run tests for missing-cell rejection, mean/std aggregation, table schemas, all expected series/labels, finite plot coordinates, and non-empty PDF/PNG outputs.
- [ ] Confirm focused failures before implementation.
- [ ] Implement report loading and the nine explicit figure programs; Figure 1 is generated from maintained diagram geometry and Figures 2-9 from run metrics/probes.
- [ ] Run plot tests and render the synthetic complete report bundle for inspection.
- [ ] Commit with `feat: regenerate all paper tables and figures`.

### Task 9: Public Documentation and Repository-Wide Verification

**Files:**
- Create: `README.md`, `docs/reproduction.md`, `docs/methods.md`, `docs/historical_audit.md`
- Modify: all files required by verification findings
- Test: `tests/smoke/test_cli.py`, `tests/smoke/test_no_legacy_inputs.py`

**Interfaces:**
- Documents exact environment setup, asset preparation, one smoke run, a complete paper run, resume, evaluation, plotting, hardware/storage expectations, and honest reproduction status levels.

- [ ] Write smoke tests for every CLI help path, all paper config compositions, absence of absolute historical paths/runtime imports, and no tracked generated artifacts.
- [ ] Confirm any new smoke test fails for missing documentation or behavior, then add the minimum required docs/behavior.
- [ ] Run formatter, linter, type checker, all non-GPU tests, dry-run coverage, package build, and `git diff --check`.
- [ ] Re-read the design acceptance gates and record exact verified and hardware-deferred gates in `docs/reproduction.md`.
- [ ] Commit with `docs: complete reproducible paper workflow`.

## Final Verification Commands

```powershell
python -m ruff format --check .
python -m ruff check .
python -m mypy src
python -m pytest -m "not gpu" -q
python -m sfor_cl.cli reproduce experiment=paper/all --verify-only
python -m build
git diff --check
git status --short
```

Expected result: formatting, linting, typing, tests, dry-run coverage, and build exit with code 0; Git status contains only intentionally uncommitted work. Full numerical paper reproduction remains a GPU execution phase and is never claimed from dry-run validation alone.
