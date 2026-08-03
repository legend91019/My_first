# Faithful Standard CL v3 Repair Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Correct the Standard CL evaluation contract without mutating v1/v2 assets, quantify the two protocol effects on an existing checkpoint, then gate literal-prompt Seq-LoRA and O-LoRA retraining.

**Architecture:** Add a v3 benchmark and explicit prompt-template identity. Route v3 through free greedy generation, full official test rows, and official normalized exact-match scoring while retaining v2 as a separately named constrained diagnostic. Add an evaluation-only checkpoint diagnostic before retraining.

**Tech Stack:** Python, dataclasses, PyTorch/Transformers, pytest, JSON/JSONL, existing remote A100 environment.

## Global Constraints

- Do not delete or overwrite v1/v2 runs, logs, data, models, or checkpoints.
- Use only idle GPU 0 or 3, one cell per GPU; never terminate another process.
- Keep Group A and the 288-cell grid paused.
- Keep all shared training settings unchanged across methods.

### Task 1: Freeze v3 protocol behavior

**Files:** `tests/unit/test_official_cl_benchmark.py`, `tests/golden/test_official_cl_asset_golden.py`, `tests/unit/test_metrics.py`, `tests/unit/test_faithful_cell_audit.py`

- [x] Add v3 config, prompt-hash, exact-match, and illegal-reporting tests.
- [x] Run only these tests against pre-v3 source and confirm expected failures.
- [x] Implement the minimal schema, preset, formatter, metric, runner, preflight, and auditor changes.
- [x] Re-run targeted tests and confirm they pass.

### Task 2: Preserve historical identities

**Files:** `src/sfor_cl/data/official.py`, `src/sfor_cl/config/presets.py`, `src/sfor_cl/config/validate.py`

- [x] Keep v1 free/enhanced/200 and v2 constrained/enhanced/200 unchanged.
- [x] Make v3 literal/free/7600 use a distinct experiment, output root, protocol hash, and stable run ID.
- [x] Add dry-run assertions for all three identities.

### Task 3: Add checkpoint diagnostics

**Files:** `scripts/diagnose_official_checkpoint.py`, focused unit tests

- [x] Restore a supplied stage checkpoint without training.
- [x] Evaluate 200 constrained, 200 free, and 7600 free using the checkpoint's original enhanced prompt.
- [x] Write predictions, scores, illegal counts, timing, config, and source checkpoint hash under a new diagnostic root.
- [x] Refuse to overwrite an existing diagnostic directory.

### Task 4: Correct reports

**Files:** `reports/protocol/standard_cl_protocol_matrix.md`, `reports/faithful_standard_cl_gate_zh.md`, `reports/faithful_standard_cl_gate_en.md`, `reports/baseline_fidelity/olora.md`

- [x] Reclassify every v2 number as closed-set 200-row diagnostic evidence.
- [x] Record official source lines, prompt hashes, full test counts, exact-match behavior, and the v3 gate state.
- [x] Remove the recommendation to start Group A.

### Task 5: Verify, deploy, and diagnose

**Files:** all changed source, tests, scripts, and reports

- [x] Run full remote pytest, lint where available, asset verification, and five-method config dry-runs.
- [x] Deploy to `/home/znsoft/my_first_formal_repo_faithful_v1` without touching runtime assets.
- [x] Confirm GPU 3 is idle and run the existing Seq-LoRA checkpoint diagnostic.
- [x] Audit outputs before deciding whether to launch v3 Seq-LoRA retraining.

### Task 6: Retrain the minimal faithful gate

**Files:** new `runs/faithful_standard_cl_v3` and `logs/faithful_standard_cl_v3` runtime outputs only

- [x] Run v3 Seq-LoRA on GPU 3 and audit the full four-stage matrix.
- [x] If Seq-LoRA passes, run v3 O-LoRA and audit it identically.
- [x] Keep Projected LoRA and SFOR paused pending explicit review of both cells.
