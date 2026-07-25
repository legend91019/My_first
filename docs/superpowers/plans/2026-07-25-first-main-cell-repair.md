# First Main Cell Repair Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce an auditable Qwen3-4B Order-1 seed-42 main result without allowing optional mechanism diagnostics to invalidate completed training.

**Architecture:** Keep outcome runs and mechanism runs separate. Main runs write predictions and the task score matrix with probes disabled; the dedicated mechanism recipe retains strict, numerically robust subspace diagnostics. Fix correctness issues in classification parsing, anchor masking, effective-update scaling, and matched single-task references before launching the remote screening slice.

**Tech Stack:** Python 3.12, NumPy, PyTorch, Transformers, PEFT, unittest/pytest, YAML-style CLI presets.

## Global Constraints

- Use `standard_cl_4`, 2,000 train and 500 test examples per task.
- Use Qwen3-4B-Base, order 1, seed 42, BF16, rank 8, alpha 16, effective batch size 8.
- Preserve strict probe failures in `revision/mechanism`; disable probes in `revision/main`.
- Do not label GORP, OLieRA, or InfLoRA approximations as faithful baselines.
- Preserve remote models, prepared data, logs, and failed runs.

---

### Task 1: Correct classification-label parsing

**Files:**
- Modify: `tests/unit/test_parsers.py`
- Modify: `src/sfor_cl/evaluation/parsers.py`

- [ ] Add a regression asserting that label `10` is parsed exactly from DBpedia labels `0..13` without colliding with `0` or `1`.
- [ ] Run the parser test and confirm the old substring matcher fails.
- [ ] Match normalized labels as complete tokens/answers and rerun the test.

### Task 2: Separate main outcomes from mechanism probes

**Files:**
- Modify: `tests/unit/test_revision_protocol.py`
- Modify: `src/sfor_cl/config/presets.py`
- Modify: `src/sfor_cl/runtime/revision_experiments.py`
- Modify: `configs/experiment/revision/main.yaml`

- [ ] Add a regression asserting every main cell resolves with probes disabled and every mechanism cell resolves with probes enabled.
- [ ] Run the protocol test and confirm main currently resolves with probes enabled.
- [ ] Add explicit `main_outcomes` recipe semantics and rerun the test.

### Task 3: Make mechanism SVD numerically robust

**Files:**
- Modify: `tests/unit/test_feature_subspaces.py`
- Modify: `src/sfor_cl/subspaces/features.py`

- [ ] Add a regression using a high-dynamic-range finite feature matrix.
- [ ] Confirm the old FP32 path is inadequate for the required residual/orthogonality tolerance.
- [ ] Compute the diagnostic SVD in FP64, construct `I - VV^T` directly from the SVD basis, validate the projector, and rerun the test.

### Task 4: Correct mechanism anchor inputs and LoRA scaling

**Files:**
- Modify: `tests/unit/test_revision_protocol.py`
- Modify: `src/sfor_cl/probes/anchors.py`
- Modify: `src/sfor_cl/training/runner.py`

- [ ] Add regressions proving padding tokens are excluded and effective-map observables include the PEFT scaling factor.
- [ ] Run the tests and confirm both old behaviors fail.
- [ ] Add attention-mask-aware anchor collection and scaled factor snapshots, then rerun tests.

### Task 5: Align single-task references with the main benchmark

**Files:**
- Modify: `tests/unit/test_revision_protocol.py`
- Modify: `src/sfor_cl/runtime/revision_experiments.py`
- Modify: `configs/experiment/revision/references.yaml`
- Modify: `docs/revision_experiments.md`

- [ ] Add a regression requiring `standard_cl_4` references for every main model and seed.
- [ ] Confirm the current reference grid fails that requirement.
- [ ] Add matched references and update bilingual experiment documentation.

### Task 6: Verify and launch the first remote group

**Files:**
- Rebuild: `dist/my_first_formal.tar.gz`
- Remote outputs: `/home/znsoft/my_first_formal/runs`

- [ ] Run static checks and the full available test suite.
- [ ] Dry-run the main recipe and verify the expected cell count/configuration.
- [ ] Update the remote source while retaining `model/weights`, `data/prepared`, and prior failed runs.
- [ ] Verify GPU 0 is idle and asset locks match.
- [ ] Run the Qwen3-4B Order-1 seed-42 first group sequentially, starting with SeqLoRA, and require a complete manifest plus finite score matrix before advancing.
