# O-LoRA Clean Component Variants Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Add pure O-LoRA+WRP, O-LoRA+effective-update drift, and O-LoRA+clean BSR variants while preserving and marking the existing projected legacy implementations.

**Architecture:** Extend the existing composable BSR and effective-update wrappers with explicit WRP, gradient-projection, and initialization-retraction switches. Cache validated device-local projectors and compute blocked residuals without materializing an identity matrix. Register the three clean variants separately and expose legacy metadata without changing old IDs or checkpoints.

**Tech Stack:** Python, PyTorch, pytest, repository YAML configuration and provenance registry.

## Global Constraints

- Do not delete or overwrite `olora_bsr` or `bod_olora` assets.
- `olora_wrp_only` retains O-LoRA orthogonality with weight `0.5` by default.
- Clean variants do not project A gradients and do not retract A at task start.
- Only post-optimizer WRP is enabled for `olora_wrp_only` and `olora_bsr_clean`.
- `olora_effective_only` adds effective-update drift loss without WRP.

### Task 1: Add failing strategy and memory tests

**Files:**
- Modify: `tests/unit/test_bsr.py`
- Modify: `tests/unit/test_effective_bsr.py`
- Modify: `tests/unit/test_bod_bsr_wiring.py`

- [ ] Add registry assertions for the three clean method contracts.
- [ ] Add a test that WRP does not materialize an identity matrix in the residual path.
- [ ] Run focused tests and confirm the new assertions fail before implementation.

### Task 2: Implement explicit effective-wrapper controls

**Files:**
- Modify: `src/sfor_cl/methods/effective_bsr.py`
- Modify: `src/sfor_cl/methods/bsr.py`

- [ ] Add `apply_wrp`, `project_a_gradients`, and `retract_initialization` switches to the effective wrapper.
- [ ] Preserve the legacy defaults for `bod_olora`.
- [ ] Cache validated device-local projectors and replace `delta @ (I-P)` with `delta - delta @ P`.
- [ ] Serialize all switches and cache only transient device tensors.

### Task 3: Register, configure, and label methods

**Files:**
- Modify: `src/sfor_cl/methods/registry.py`
- Modify: `src/sfor_cl/methods/provenance.py`
- Modify: `src/sfor_cl/config/validate.py`
- Modify: `src/sfor_cl/training/runner.py`
- Create: `configs/method/olora_effective_only.yaml`
- Create: `configs/method/olora_bsr_clean.yaml`
- Modify: `configs/method/olora_wrp_only.yaml`

- [ ] Register `olora_effective_only` and `olora_bsr_clean`.
- [ ] Mark `olora_bsr` and `bod_olora` as legacy metadata without changing their IDs.
- [ ] Include clean effective methods in feature-collector and loss-audit paths.
- [ ] Set pure WRP config orthogonality weight to `0.5`.

### Task 4: Verify

- [ ] Run focused unit tests for BSR/effective BSR/config wiring.
- [ ] Run the broader repository test suite.
- [ ] Inspect `git diff` and report any remaining memory limitation without starting a main experiment.
