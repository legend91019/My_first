# Qwen3 Training Memory Repair Implementation Plan

**Goal:** Reduce Qwen3-8B training peak memory by enabling activation checkpointing and disabling the decoder KV cache before running the SFOR-family trace cohort.

**Architecture:** Keep the change at the shared model factory boundary so all training paths receive the same preparation. Add a small, directly testable helper that applies `use_cache=False`, gradient checkpointing, and input-gradient support, then preserve the existing PEFT and full-tuning branches.

**Tech Stack:** Python, PyTorch, Transformers, PEFT, pytest.

## Global Constraints

- Preserve `/diskd/znsoft/sfor_runs/sfor_family_trace_v1_20260828` and its logs for failure audit.
- Use a new deployment identity and new retry namespace for any rerun.
- Do not use GPU 0; the retry gate must use physical GPU 1 only, with `CUDA_VISIBLE_DEVICES=1`.
- Run only the existing `sfor_family_trace_v1` gate cell first: `projected_lora_wrp`, seed `42`.
- Do not start the main, rank-scaling, or unrelated experiments.

### Task 1: Model preparation regression coverage

**Files:**
- Modify: `tests/unit/test_model_factory.py`

Add tests for a fake training model asserting that preparation sets `config.use_cache` to `False`, calls `gradient_checkpointing_enable`, and calls `enable_input_require_grads`.

### Task 2: Minimal shared model preparation fix

**Files:**
- Modify: `src/sfor_cl/models/factory.py`

Add `prepare_model_for_training(model)` and call it immediately after `from_pretrained` and before the full-tuning/PEFT branch. Do not change adapter definitions or experiment configuration.

### Task 3: Verification and isolated gate

Run the focused regression tests, `python -m compileall -q src tests`, `git diff --check`, and the two recipe dry-runs. Create a new deployment identity, deploy without deleting old deployments, inspect GPU 1, and run only the gate in a new retry namespace. Read the resulting manifest, resource audit, and log tail once before deciding whether to schedule the remaining cells.
