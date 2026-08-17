# MMLU General Ability Evaluation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Add an isolated Qwen3-8B MMLU collateral-damage evaluation for the four available CL methods and three seeds, without changing Standard CL training or aggregation.

**Architecture:** A standalone evaluator will load the frozen base or a final CL checkpoint, apply the checkpoint's adapter state, score the official MMLU test examples by four-choice conditional log-probability, and write immutable per-cell manifests/results. A separate launcher will discover/validate the 12 existing checkpoints and run one cell at a time on GPU0.

**Tech Stack:** Python, PyTorch, Transformers/PEFT, JSON/JSONL, pytest.

## Global Constraints

- Benchmark role is collateral-damage/general-ability evaluation only, not a Standard CL benchmark or TRACE replacement.
- Model is Qwen3-8B; methods are seq_lora, olora, projected_lora, and sfor; seeds are 42, 2026, and 38.
- Use official MMLU 57 subjects, zero-shot four-choice conditional log-probability, deterministic evaluation, and no tuning.
- Use a new `mmlu_general_ability_v1` namespace and preserve all existing runs and checkpoints.
- O-LoRA must activate all cumulative LoRA blocks in the final checkpoint.

### Task 1: Define MMLU assets and scoring contract

**Files:**
- Create: `configs/experiment/mmlu_general_ability_v1.yaml`
- Create: `src/sfor_cl/evaluation/mmlu.py`
- Create: `tests/unit/test_mmlu_evaluation.py`
- Create: `reports/protocol/mmlu_general_ability_v1.md`

- [ ] Write failing tests for 57-subject asset validation, deterministic option ordering, and conditional-log-prob choice selection.
- [ ] Verify the tests fail because the MMLU evaluator does not yet exist.
- [ ] Implement manifest-driven subject loading, canonical zero-shot prompt formatting, batched choice log-prob scoring, and aggregate statistics.
- [ ] Run the focused tests and then the existing evaluation tests.
- [ ] Record source/version/hash and the explicit adapted relationship to O-LoRA Table 3.

### Task 2: Load final CL checkpoints without retraining

**Files:**
- Create: `src/sfor_cl/runtime/mmlu_experiments.py`
- Modify: `src/sfor_cl/training/checkpoint.py` only if the existing adapter-only restore cannot load final stages.
- Create: `tests/unit/test_mmlu_checkpoint_discovery.py`

- [ ] Write failing tests requiring exactly four methods × three seeds, Qwen3-8B, final stage, and distinct checkpoint identity hashes.
- [ ] Verify the tests fail before discovery/validation is implemented.
- [ ] Implement read-only checkpoint discovery and validation; reject missing, mixed-model, non-final, or duplicate checkpoints.
- [ ] Implement cumulative O-LoRA adapter activation using the checkpoint's stored block state.
- [ ] Run focused discovery/restore tests without loading a GPU model.

### Task 3: Run isolated 12-cell evaluation and report

**Files:**
- Create: `scripts/run_mmlu_general_ability_v1.py`
- Create: `tests/unit/test_mmlu_manifest.py`
- Create: `reports/mmlu_general_ability_v1/README.md`

- [ ] Write failing tests for namespace isolation, Base reference identity, seed aggregation, and rerun/skip behavior.
- [ ] Verify the tests fail for the missing launcher/manifest behavior.
- [ ] Implement Base plus 12 read-only inference cells, one GPU assignment, JSON/JSONL outputs, and mean ± std aggregation.
- [ ] Run all focused tests and a CPU dry-run with fake logits before remote deployment.
- [ ] Deploy to a new remote namespace and start GPU0 only after checkpoint discovery passes.
