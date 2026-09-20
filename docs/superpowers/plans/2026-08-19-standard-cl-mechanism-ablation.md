# Standard CL Mechanism Tracking and Projected/SFOR Ablation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build, verify, deploy, and execute the approved 15-cell Qwen3-8B mechanism cohort and six-cell Projected/SFOR factorial ablation without exposing Projected LoRA+BSR in paper-facing outputs.

**Architecture:** Add block-aware mechanism metric primitives and a bounded probe evaluator outside the main runner, then connect them through narrow callbacks. Add explicit method identities for Projected+WRP, Projected+Freeze-B, and diagnostic O-LoRA+WRP so configuration flags cannot be silently ignored. Use isolated experiment recipes and reporting loaders with strict protocol, deployment, probe, and completeness contracts.

**Tech Stack:** Python 3.11, PyTorch, Transformers/PEFT, NumPy, pandas/PyArrow, pytest, SciPy, YAML, shell deployment scripts, NVIDIA A100 GPUs.

## Global Constraints

- Qwen3-8B Base, Official CL Benchmark v3, Order-1, seeds 42/2026/38.
- Shared Standard CL settings remain identical to the completed main experiment.
- Mechanism cells stop after DBpedia and Amazon; ablation cells complete all four tasks.
- Projected LoRA+BSR is excluded from new recipes and reports; archival runs are not deleted.
- Use new run namespaces and never overwrite prior runs.
- Use only free GPUs 1, 2, and 3, one training cell per GPU, without terminating other processes.
- Check running experiments at intervals of at least 20 minutes.
- Preserve all unrelated dirty-worktree changes.

---

### Task 1: Freeze the experiment contracts

**Files:**
- Create: `configs/experiment/revision/mechanism_trace_v1.yaml`
- Create: `configs/experiment/revision/projected_ablation_v1.yaml`
- Create: `reports/protocol/mechanism_trace_v1.md`
- Modify: `src/sfor_cl/runtime/revision_experiments.py`
- Test: `tests/unit/test_mechanism_experiments.py`

**Interfaces:**
- Produces: `expand_mechanism_trace_v1()` with 15 unique cells and `expand_projected_ablation_v1()` with six new cells plus six explicit reuse records.
- Produces: stable namespaces, expected method allowlists, max-task limits, probe contract hash, and paper exclusion rules.

- [ ] Write tests asserting exact models, order, seeds, methods, cell counts, method labels, two-task/full-task limits, and absence of `bod_projected_lora`.
- [ ] Run `pytest tests/unit/test_mechanism_experiments.py -v` and confirm the new imports fail.
- [ ] Implement the two recipe expanders and YAML contracts with deterministic cell IDs.
- [ ] Add the protocol report with formulas, probe source, aggregation, and reuse rules.
- [ ] Re-run the focused test and require all assertions to pass.

### Task 2: Implement explicit factorial strategies

**Files:**
- Modify: `src/sfor_cl/methods/sfor.py`
- Modify: `src/sfor_cl/methods/registry.py`
- Modify: `src/sfor_cl/methods/provenance.py`
- Modify: `src/sfor_cl/training/runner.py`
- Test: `tests/unit/test_projected_factorial.py`

**Interfaces:**
- Produces method identities `projected_lora_wrp`, `projected_lora_freeze_b`, and `olora_wrp_diagnostic`.
- Guarantees historical A-gradient projection for all Projected/SFOR variants while changing only `freeze_b` and `wrp`.

- [ ] Write parameter-level tests for Task-2 `requires_grad`, projected A gradients, B equality, and WRP pre/post blocked residuals.
- [ ] Run the focused tests and confirm the registry currently fails the requested behavior.
- [ ] Make `SforStrategy.after_task()` enforce frozen B only when `freeze_b=True`.
- [ ] Wire explicit factories whose behavior is independent of ignored YAML flags.
- [ ] Add method provenance labels and feature-collector eligibility.
- [ ] Run the focused tests and the existing BSR/O-LoRA fidelity tests.

### Task 3: Add block-aware effective-drift metrics

**Files:**
- Modify: `src/sfor_cl/probes/mechanism.py`
- Create: `src/sfor_cl/probes/trace.py`
- Test: `tests/unit/test_mechanism_trace.py`

**Interfaces:**
- Produces `LayerFactorAnchor`, `LayerTrace`, `capture_factor_anchor()`, `measure_layer_trace()`, and `aggregate_layer_traces()`.
- Supports shared adapters and O-LoRA task-block spans without materializing full model weights.

- [ ] Write dense-reference tests for A/B relative drift, scaled BA drift, historical/new-block decomposition, old-subspace energy, and zero-drift edge cases.
- [ ] Run the focused tests and verify failure before implementation.
- [ ] Implement finite, dimension-checked metric functions using Gram identities where possible.
- [ ] Aggregate squared norms across layers before square roots and ratios.
- [ ] Run focused tests and existing mechanism primitive tests.

### Task 4: Add deterministic 512-row probe evaluation

**Files:**
- Create: `src/sfor_cl/probes/dataset.py`
- Create: `src/sfor_cl/probes/evaluator.py`
- Modify: `src/sfor_cl/config/schema.py`
- Modify: `configs/probe/paper.yaml`
- Test: `tests/unit/test_mechanism_probe_dataset.py`
- Test: `tests/unit/test_mechanism_probe_evaluator.py`

**Interfaces:**
- Produces `select_stratified_probe(rows, labels, size, seed)` and `ProbeAssetManifest`.
- Produces a streamed evaluator returning full-vocab answer-token KL, loss, diagnostic accuracy, invalid count, and optional free-generation exact match.

- [ ] Write golden tests for 512 unique deterministic indices, class coverage, stable content hash, and no mutation of source rows.
- [ ] Write synthetic-logit tests for zero KL at the anchor and positive finite KL/loss change after perturbation.
- [ ] Implement CPU-backed anchor logits and bounded GPU batches so probe evaluation does not retain full-vocabulary tensors on GPU.
- [ ] Add config fields for probe size 512, interval 10, analysis seed, probe batch size, and stage-2-only tracing.
- [ ] Run both focused test modules.

### Task 5: Integrate step-0/every-10/final tracing and compact anchors

**Files:**
- Create: `src/sfor_cl/training/mechanism_trace.py`
- Modify: `src/sfor_cl/training/runner.py`
- Modify: `src/sfor_cl/training/checkpoint.py`
- Test: `tests/integration/test_mechanism_trace_runner.py`

**Interfaces:**
- Consumes the factor and probe APIs from Tasks 3-4.
- Produces `probes/task2_steps.parquet`, `probes/layers.parquet`, `probes/probe_manifest.json`, and `stages/stage_01/mechanism_anchor.safetensors`.

- [ ] Write a tiny two-task integration test expecting trace steps `[0, 10, ..., final]`, finite metrics, unchanged optimizer-step counts, and a resumable Task-1 anchor.
- [ ] Verify the integration test fails with the current stage-only KL behavior.
- [ ] Add a trace controller that switches to evaluation mode, uses inference mode, restores training mode, and never changes gradients or scheduler state.
- [ ] Record per-layer and aggregate rows with method, seed, stage, local step, sequence step, and hashes.
- [ ] Add a max-task contract that stops mechanism cells after Task 2 without pretending a four-task summary is complete.
- [ ] Run the integration and resume tests.

### Task 6: Build analysis, correlations, and the four-panel figure

**Files:**
- Create: `src/sfor_cl/reporting/mechanism_trace.py`
- Modify: `src/sfor_cl/reporting/revision_figures.py`
- Test: `tests/integration/test_mechanism_trace_reporting.py`

**Interfaces:**
- Produces per-run and per-method Spearman tables, a step-controlled correlation table, the four-panel PDF/PNG, and the Projected/SFOR ablation table.

- [ ] Write fixtures with known monotonic and step-confounded traces.
- [ ] Assert within-run correlations are calculated before seed aggregation and incomplete cohorts are rejected.
- [ ] Implement method allowlists that exclude Projected LoRA+BSR and require all expected seeds.
- [ ] Render factor drift, effective BA drift, old-subspace drift, and functional-damage panels with consistent method colors.
- [ ] Run reporting tests and inspect generated figure dimensions and nonblank pixels.

### Task 7: Verify, deploy, and audit identities

**Files:**
- Create: `scripts/run_mechanism_trace_v1.py`
- Create: `scripts/run_projected_ablation_v1.py`
- Create: `scripts/audit_mechanism_trace_v1.py`
- Modify: `docs/revision_experiments.md`

**Interfaces:**
- Produces a deployment archive, `DEPLOYMENT.json`, immutable config hashes, dry-run cell manifests, and a preflight GPU/process report.

- [ ] Run focused tests, then the complete pytest suite and golden tests.
- [ ] Dry-run all 21 new cells and assert one shared protocol hash, exact method/seed coverage, correct task limits, and no output-root collisions.
- [ ] Create a clean deployment archive from the verified tree without modifying unrelated user changes.
- [ ] Upload to a new remote deployment directory and verify archive, commit, tree, code, asset, and config hashes.
- [ ] Check GPU1/2/3 ownership and availability without terminating any process.

### Task 8: Execute the counted gate and three-GPU queues

**Files:**
- Remote output: `/diskd/znsoft/sfor_runs/projected_ablation_v1_20260819`
- Remote output: `/diskd/znsoft/sfor_runs/mechanism_trace_v1_20260819`
- Create after completion: `reports/results/mechanism_trace_v1.md`

**Interfaces:**
- Produces six complete ablation cells, 15 complete mechanism cells, figures, correlation tables, resource summaries, and absolute artifact paths.

- [ ] Launch Projected+WRP seed42 as the counted gate and save its PID/log/GPU identity.
- [ ] Validate 64 Task-2 points, finite values, anchor/probe hashes, freeze/WRP behavior, standard metrics, and resource accounting.
- [ ] Dispatch remaining cells dynamically to free GPUs 1/2/3 with one cell per GPU.
- [ ] Check no more often than every 20 minutes unless a process exits; stop expansion on the first failed cell.
- [ ] Verify every final cell and then compact large optimizer snapshots while retaining approved artifacts.
- [ ] Generate the bilingual final report with reuse provenance, metrics, correlations, resources, hashes, paths, and remaining limitations.
