# Faithful Rank and Qwen3 Scaling Ablations Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Add faithful Standard CL rank and Qwen3 fixed-rank model-size ablations with complete four-task metrics and endpoint mechanism diagnostics.

**Architecture:** Extend the revision experiment planner with two isolated recipes. Both use `official_cl_benchmark_v3`, `order_1`, three paper seeds, free generation, and full test evaluation. Rank changes are paired with `alpha/r=4`; scaling fixes `rank=8, alpha=32` and records actual trainable/stored capacity.

**Tech Stack:** Python dataclasses, existing `compose_paper_config`, revision planner, pytest, remote GPU runner.

## Global Constraints

- Do not overwrite old runs, configs, manifests, or deployment identities.
- Do not reuse old `trace` benchmark or old `scaling` outputs.
- Rank cohort: Qwen3-8B, five methods, ranks 4/8/16/32, Order-1, seeds 42/2026/38.
- Scaling cohort: Qwen3 0.6B/1.7B/4B/8B/14B, five methods, rank 8, alpha 32, Order-1, seeds 42/2026/38.
- Seq-LoRA is retained for macro metrics; endpoint mechanism metrics are required for Projected-LoRA, SFOR, O-LoRA, and O-LoRA+BSR.
- Four-task training and complete 7,600-example test evaluation are mandatory.

### Task 1: Add faithful ablation recipes

**Files:**
- Modify: `src/sfor_cl/runtime/revision_experiments.py`
- Create: `configs/experiment/revision/rank_ablation_v1.yaml`
- Create: `configs/experiment/revision/qwen3_scaling_v1.yaml`
- Test: `tests/unit/test_ablation_experiments.py`

- [ ] Add exact factorial grids and audit helpers for the two recipes.
- [ ] Add tests for cell counts, axes, benchmark, order, seeds, rank/alpha pairs, and method sets.

### Task 2: Bind endpoint diagnostics to full-task runs

**Files:**
- Modify: `src/sfor_cl/config/presets.py`
- Modify: `src/sfor_cl/training/runner.py`
- Modify: `src/sfor_cl/reporting/revision.py`
- Test: `tests/unit/test_ablation_experiments.py`

- [ ] Enable endpoint probe capture for the new variants without enabling 64-point Task-2 tracing.
- [ ] Emit one endpoint row per completed stage with `effective_drift_norm`, `old_subspace_drift_norm`, and `full_vocab_kl` when anchors exist; otherwise emit explicit unavailable status.
- [ ] Ensure reports never fabricate endpoint values from summaries.

### Task 3: Validate and deploy

**Files:**
- Modify: `reports/protocol/ablation_protocol_matrix.md`
- Create: `reports/ablation_release_audit.md`

- [ ] Run focused tests, full pytest, recipe dry-runs, and deployment hash audit.
- [ ] Run one Qwen3-8B rank-4 seed-42 pilot and one Qwen3-0.6B scaling seed-42 pilot.
- [ ] Pilot 14B methods in increasing memory-risk order before full expansion.

### Task 4: Generate result artifacts

**Files:**
- Create: `src/sfor_cl/reporting/ablation.py`
- Create: `reports/ablation_results/`

- [ ] Produce macro tables with AA/LA/BWT/FM mean +/- std.
- [ ] Produce endpoint mechanism tables and rank/scaling figures only from raw run artifacts.
- [ ] Include trainable/stored parameters, wall time, peak memory, invalid outputs, and incomplete-cell status.

