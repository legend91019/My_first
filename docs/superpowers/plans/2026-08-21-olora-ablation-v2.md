# O-LoRA Component Ablation v2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Add and execute a six-cell Qwen3-8B Order-1 O-LoRA component ablation containing `olora_wrp_only` and a new `olora_bsr_no_wrp` variant.

**Architecture:** Preserve the existing O-LoRA and BSR composition. Add one explicit `apply_wrp` switch to `BsrStrategy`; the new variant retains O-LoRA orthogonality, task-block growth, and BSR gradient projection while skipping initialization/step WRP. Add a new revision recipe and isolated output namespace so prior OOM assets are untouched.

**Tech Stack:** Python, PyTorch, pytest, Hydra-style config composition, existing deployment/package scripts.

## Global Constraints

- Qwen3-8B, official CL Benchmark v3, Order-1, seeds 38/42/2026, four tasks.
- Do not overwrite or delete `/diskd/znsoft/sfor_runs/olora_ablation_v2_20260821`.
- Use a new output namespace for this attempt.
- Use CUDA-visible GPUs 1 and 2 only for the sharded process; do not terminate unrelated processes.
- Do not alter rank, optimizer, data, prompt, or shared training protocol.

### Task 1: Add explicit BSR WRP switch

**Files:** `src/sfor_cl/methods/bsr.py`, `src/sfor_cl/methods/registry.py`, `src/sfor_cl/config/validate.py`, `src/sfor_cl/methods/provenance.py`, `configs/method/olora_bsr_no_wrp.yaml`, `tests/unit/test_bsr.py`.

- Add `apply_wrp: bool = True` to `BsrStrategy`.
- Skip task-start retraction and post-step `wrp_tensor` when false; retain BSR gradient projection and host O-LoRA penalty.
- Serialize and restore the switch; reject mismatched checkpoints.
- Register `olora_bsr_no_wrp` and test that it retains weight `0.5`, reports `applies_wrp=False`, and does not mutate through WRP.

### Task 2: Add isolated six-cell recipe

**Files:** `src/sfor_cl/runtime/revision_experiments.py`, `configs/experiment/revision/olora_ablation_v2.yaml`, `scripts/run_olora_ablation_v2.py`, `tests/unit/test_mechanism_experiments.py`.

- Add `expand_olora_ablation_v2()` with methods `olora_wrp_only` and `olora_bsr_no_wrp`, seeds 38/42/2026, Order-1, Qwen3-8B, four tasks.
- Use `/diskd/znsoft/sfor_runs/olora_ablation_v3_20260821` and matching logs as the new namespace.
- Bind cells to the current deployment identity before execution.
- Require six unique cell IDs and no reuse of the failed v2 root.

### Task 3: Verify locally and deploy

- Run targeted BSR and recipe tests, then the complete local pytest suite available in the repository.
- Commit the implementation and package the committed tree using the existing deployment workflow.
- Run remote dry-run and deployment/hash audit before execution.

### Task 4: Execute and audit six cells

- Start only after the deployment audit passes.
- Run the six cells in a sharded `CUDA_VISIBLE_DEVICES=1,2` process if the model loader reports an automatic device map; otherwise run one cell per free GPU sequentially.
- Save logs, manifests, summaries, task matrices, resource costs, and failure traces.
- Do not claim completion until all six manifests are complete and all four task stages have valid artifacts.
