# O-LoRA Component Ablation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Register the bundled hard-protection intermediate and add isolated mechanism/ablation recipes for the two requested intermediate variants.

**Architecture:** Reuse `EffectiveUpdateBsrStrategy` and `OLoraStrategy`; `olora_hard_only` supplies `lambda_eff=0` while retaining legacy projection, initialization retraction, and WRP, and `olora_effective_only` disables the hard package. Add executable recipe expansion beside existing revision recipes, with fresh namespaces/output roots and no changes to `main` or legacy recipes.

**Tech Stack:** Python 3.11+, PyTorch, pytest, existing `ExperimentCell`/`compose_paper_config` runtime.

## Global Constraints

- Preserve `olora_bsr`, `olora_bsr_no_wrp`, `olora_wrp_only`, `bod_olora`, and their existing recipes unchanged.
- Use official `official_cl_benchmark_v3`, Qwen3-8B, Order-1, seeds 42/2026/38, rank 8, alpha 32, and the existing trainer/evaluation defaults.
- Do not launch experiments or modify/delete remote or local result assets.
- New recipes must not be included in `main` or any main aggregation.

### Task 1: Add failing wiring tests

**Files:**
- Modify: `tests/unit/test_bsr.py`
- Modify: `tests/unit/test_effective_bsr.py`

**Interfaces:**
- Consumes: `create_method`, `MethodConfig`, existing `EffectiveUpdateBsrStrategy` attributes.
- Produces: executable assertions for `olora_hard_only`, `olora_effective_only`, and unchanged legacy variants.

- [ ] **Step 1: Write the failing test**

Add a test asserting `olora_hard_only` resolves to the effective-update wrapper with O-LoRA weight `0.5`, `lambda_eff == 0`, WRP/projection/retraction enabled, and `projects_a` true. Add it to the existing method-flag parametrization as the hard-only row.

- [ ] **Step 2: Run the focused test to verify it fails**

Run: `python -m pytest tests/unit/test_bsr.py tests/unit/test_effective_bsr.py -k "hard_only" -q`

Expected: FAIL because the method is not registered.

### Task 2: Implement method registration and validation

**Files:**
- Modify: `src/sfor_cl/methods/registry.py`
- Modify: `src/sfor_cl/config/validate.py`

**Interfaces:**
- Consumes: `MethodConfig.bsr_effective_weight`, `EffectiveUpdateBsrStrategy` constructor.
- Produces: `create_method("olora_hard_only", config)` with the legacy hard package and zero effective loss.

- [ ] **Step 1: Write minimal implementation**

Register `olora_hard_only` in `REGISTERED_METHODS` and add a config-aware factory:

```python
if name == "olora_hard_only":
    return EffectiveUpdateBsrStrategy(
        OLoraStrategy(weight=config.orthogonality_weight, base_rank=config.rank),
        "task_block",
        lambda_eff=0.0,
        tau=config.tau,
        k_min=config.k_min,
        max_k=config.max_k,
        wide_max_k=config.bsr_wide_max_k,
        apply_wrp=True,
        project_a_gradients=True,
        retract_initialization=True,
    )
```

Include the method in the validation set that checks BSR weight/core bounds.

- [ ] **Step 2: Run the focused test to verify it passes**

Run: `python -m pytest tests/unit/test_bsr.py tests/unit/test_effective_bsr.py -k "hard_only or effective_only or bod_olora" -q`

Expected: PASS.

### Task 3: Add executable recipe expansions and tests

**Files:**
- Modify: `src/sfor_cl/runtime/revision_experiments.py`
- Modify: `tests/unit/test_mechanism_experiments.py`
- Modify: `tests/unit/test_revision_protocol.py`
- Modify: `docs/revision_experiments.md`

**Interfaces:**
- Consumes: `_grid`, `PAPER_SEEDS`, `FAITHFUL_MAIN_BENCHMARK`, and the new method ID.
- Produces: `expand_olora_component_trace_v1()` and `expand_olora_component_ablation_v1()`; both are available through `expand_revision_recipe`.

- [ ] **Step 1: Write failing recipe tests**

Assert each new expansion has 6 cells, exactly the two methods `olora_hard_only`, `olora_effective_only`, Qwen3-8B, official v3, Order-1, seeds 42/2026/38, a unique variant, and a fresh output root. Assert trace cells include `experiment.max_tasks=2` and probe interval 10; assert full ablation cells do not add a max-task cap and retain the same probe contract.

- [ ] **Step 2: Run recipe tests to verify they fail**

Run: `python -m pytest tests/unit/test_mechanism_experiments.py tests/unit/test_revision_protocol.py -k "component" -q`

Expected: FAIL because the functions and recipe keys do not exist.

- [ ] **Step 3: Implement minimal recipe expansions**

Add `OLORA_COMPONENT_METHODS`, two `_grid` helpers, and recipe keys. Use output roots `/diskd/znsoft/sfor_runs/olora_component_trace_v1_20260825` and `/diskd/znsoft/sfor_runs/olora_component_ablation_v1_20260825`. Use mechanism variant names matching each recipe and the existing 512-sample/analysis-seed/probe-batch overrides.

- [ ] **Step 4: Update protocol documentation**

Document the two-intermediate table, the two new recipe names, six-cell counts, and explicit non-merging with legacy `olora_ablation_v1/v2` and `main`.

- [ ] **Step 5: Run recipe tests to verify they pass**

Run: `python -m pytest tests/unit/test_mechanism_experiments.py tests/unit/test_revision_protocol.py -k "component or main_grid" -q`

Expected: PASS.

### Task 4: Full verification and dry-run only

**Files:**
- No production files beyond Tasks 1-3.

- [ ] **Step 1: Compile changed modules**

Run: `python -m compileall -q src/sfor_cl/methods/registry.py src/sfor_cl/config/validate.py src/sfor_cl/runtime/revision_experiments.py`

- [ ] **Step 2: Run the complete relevant test set**

Run: `python -m pytest tests/unit/test_bsr.py tests/unit/test_effective_bsr.py tests/unit/test_mechanism_experiments.py tests/unit/test_revision_protocol.py tests/smoke/test_documentation.py -q`

- [ ] **Step 3: Audit recipe commands without execution**

Run: `python -c "from sfor_cl.runtime.revision_experiments import expand_revision_recipe; print(len(expand_revision_recipe('olora_component_trace_v1'))); print(len(expand_revision_recipe('olora_component_ablation_v1'))); print(expand_revision_recipe('olora_component_trace_v1')[0].command())"`

Expected: `6`, `6`, and a dry-run command containing `method=olora_hard_only` or the corresponding cell method, official v3, Order-1, and the new output root.

- [ ] **Step 4: Inspect git diff and report deployment protocol**

Run: `git diff --check; git diff --stat; git status --short`

Do not start a GPU process. Provide the user with review/deployment prompts and the exact protocol summary.
