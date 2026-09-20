# SD-LoRA Repair And Main Extension Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Repair audited SD-LoRA/protocol defects, extend the main table with IncLoRA and Mature SFOR, and launch exactly 72 corrected/new main cells.

**Architecture:** Preserve the existing strategy/runner boundaries. Fix SD-LoRA at its block-promotion transition, make feature collection explicitly checkpointable, centralize recipe selection application, and validate completed runs against the requested cell rather than trusting a status bit.

**Tech Stack:** Python 3.10+, PyTorch, PEFT, Hydra/OmegaConf, pytest, Ruff, SSH, nohup/tmux, NVIDIA A100.

## Global Constraints

- Keep rank 8, alpha 16, one epoch, all data sizes, seeds, optimizer settings, and per-task scheduler behavior unchanged for main experiments.
- Preserve every existing local and remote model, data, run, log, and failed-run artifact.
- Use only idle physical GPU 0 and GPU 3; never use or terminate work on GPU 1/2.
- Stop remote launch on test, asset, GPU ownership, OOM, NaN, or configuration failures.

---

### Task 1: Preserve SD-LoRA Function And Freeze History

**Files:**
- Modify: `tests/unit/test_sd_lora.py`
- Modify: `tests/unit/test_bsr.py`
- Modify: `src/sfor_cl/models/block_mixture.py`
- Modify: `src/sfor_cl/methods/sd_lora.py`

**Interfaces:**
- `BlockMixtureController.promote_current()` consumes the current block span and promotes a compensated, frozen gate.
- `sd_mixture_delta()` continues to evaluate normalized historical directions and an unnormalized current block.

- [ ] Add a test comparing layer output immediately before and after promotion; run it and observe the audited discontinuity.
- [ ] Add tests that promoted/restored historical gates have `requires_grad=False` and do not change during a later optimizer step; observe failure.
- [ ] Pass the current A/B block to promotion, multiply the gate by the finite positive norm product, and freeze the promoted parameter.
- [ ] Restore historical gates frozen and current gates trainable.
- [ ] Run `pytest tests/unit/test_sd_lora.py tests/unit/test_bsr.py -q` and confirm all tests pass.

### Task 2: Persist Historical Feature Evidence Across Resume

**Files:**
- Modify: `tests/unit/test_feature_subspaces.py`
- Modify: `tests/integration/test_method_resume.py`
- Modify: `src/sfor_cl/subspaces/features.py`
- Modify: `src/sfor_cl/training/runner.py`

**Interfaces:**
- `HistoricalFeatureCollector.state_dict() -> dict[str, Any]` returns CPU-safe sample state.
- `HistoricalFeatureCollector.load_state_dict(state)` validates and restores the sample budget/chunks.

- [ ] Add a collector state round-trip test and a three-task interrupted/uninterrupted projector-equivalence test; observe failure because samples are absent after restore.
- [ ] Implement validated collector serialization without serializing hooks or attention masks.
- [ ] Add `feature_collector` to stage runtime state and restore it before the resumed task attaches hooks.
- [ ] Run the focused feature/resume tests and confirm equality of final projectors.

### Task 3: Fix Fixed-Total Configuration And Extend Main Grid

**Files:**
- Modify: `tests/unit/test_revision_protocol.py`
- Modify: `tests/unit/test_slice_runner.py`
- Modify: `tests/unit/test_protocol_audit.py`
- Modify: `src/sfor_cl/runtime/revision_experiments.py`
- Modify: `scripts/run_revision_slice.py`

**Interfaces:**
- Recipe cells may carry an explicit `method.alpha` override.
- `prepare_execution_cells()` applies the validation lock to `main` and `fixed_total_rank`.

- [ ] Add failing assertions that fixed-total task blocks resolve to rank 2/alpha 4 and inherit selected InfLoRA thresholds.
- [ ] Add failing assertions that the main grid contains IncLoRA and Mature SFOR in every model/order/seed combination and totals 288 cells.
- [ ] Add fixed alpha overrides and apply selection metadata to fixed-total execution.
- [ ] Add IncLoRA and Mature SFOR as fixed-protocol main methods without invented tuning values.
- [ ] Run the focused protocol/slice tests and inspect dry-run commands for all 72 scoped cells.

### Task 4: Close Secondary Audit Gaps

**Files:**
- Modify: `tests/unit/test_parsers.py`
- Modify: `tests/unit/test_slice_runner.py`
- Modify: `tests/unit/test_protocol_audit.py`
- Modify: `src/sfor_cl/training/runner.py`
- Modify: `src/sfor_cl/runtime/slice_runner.py`
- Modify prepared-data validation modules identified by the failing tests.

**Interfaces:**
- Evaluation consumes the task schema's fixed label vocabulary.
- Completed-run validation consumes an `ExperimentCell` and verifies provenance/config plus `metrics/task_score_matrix.csv`.
- Task audit auxiliary-forward counts include teacher and InfLoRA forwards.

- [ ] Add one failing regression test per audit gap: schema labels, stale completed run rejection, teacher-forward cost, history status, and data count/fingerprint validation.
- [ ] Implement each minimal fix separately and rerun its focused test before moving on.
- [ ] Confirm the hardened skip logic still recognizes a valid complete run.

### Task 5: Full Verification And Review

**Files:**
- Modify only files required by failures discovered in verification.

- [ ] Run `PYTHONPATH=src .tools/venv/Scripts/python.exe -m pytest -q` and require zero failures.
- [ ] Run `.tools/venv/Scripts/python.exe -m ruff check src tests scripts` and require zero errors.
- [ ] Inspect `git diff --check`, `git diff --stat`, and the complete diff for unintended scientific-setting changes.
- [ ] Run main/fixed-total dry-runs and programmatically assert method counts, ranks, alpha, epochs, variants, orders, and seeds.
- [ ] Commit the reviewed implementation with an auditable message.

### Task 6: Deploy And Launch The Scoped Remote Grid

**Files:**
- Create a new deployment directory under `/home/znsoft/` or update code only in an explicitly versioned deployment while symlinking existing immutable model/data assets.
- Create new uniquely named remote logs/runs for the corrected deployment.

- [ ] Transfer the exact committed archive, verify its SHA256, and record the deployed commit.
- [ ] Link existing model/data assets only; create fresh namespaced run/log directories and install editable code with `--no-deps`.
- [ ] Run remote full pytest and four dataset plus model asset verifications.
- [ ] Confirm physical GPU 0 and GPU 3 are idle and no SFOR launcher is active.
- [ ] Dry-run exactly the 72 corrected/new cells and verify all shared settings and fixed selection metadata.
- [ ] Launch two serial fail-fast queues, one per idle GPU, without touching GPU 1/2.
- [ ] Monitor until the first corrected SD-LoRA cell completes; report metrics, elapsed time, ETA, PIDs, GPU state, and artifact paths.
