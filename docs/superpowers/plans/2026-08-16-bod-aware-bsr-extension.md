# BOD-Aware BSR Extension Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement, audit, validate, and gate `bod_projected_lora` and `bod_olora` without changing SFOR or overwriting historical BSR methods.

**Architecture:** Extend the historical feature collector so one SVD yields an unchanged narrow safe projector and a fixed-cap wider core. A new strategy wrapper composes either Projected LoRA or O-LoRA with shared WRP and a gauge-invariant effective-update drift loss. Configuration and experiment orchestration use an isolated `bod_bsr_v1` extension namespace and bind their own validation evidence and deployment identity.

**Tech Stack:** Python 3.11, PyTorch, PEFT LoRA, NumPy SVD, Hydra-style YAML configuration, pytest.

## Global Constraints

- Preserve existing `sfor`, `olora_bsr`, and `sd_lora_bsr` behavior and assets.
- Add only `bod_projected_lora` and `bod_olora`; do not add SD-LoRA+BSR.
- Use the faithful official-v3 prompt, data, free generation, and complete 7,600 test rows per task.
- Reuse `wrp_tensor()` and the existing narrow projector exactly.
- Use a fixed wide-core cap of 64 and tune only `lambda_eff` over `0.01`, `0.1`, `1.0`, and `10.0`.
- Never materialize the full `B @ A` matrix in the BSR loss.
- Do not launch the 36-cell extension without explicit user confirmation.
- Preserve unrelated dirty-worktree changes and stage only files owned by each task.

---

### Task 1: Dual Historical Subspace API

**Files:**
- Modify: `src/sfor_cl/subspaces/features.py`
- Test: `tests/unit/test_feature_subspaces.py`

**Interfaces:**
- Produces: `HistoricalSubspace.wide_core`, `HistoricalSubspace.wide_rank`, and `HistoricalFeatureCollector.subspaces(tau, k_min, max_k, wide_max_k)`.
- Preserves: `HistoricalFeatureCollector.projectors(tau, k_min, max_k)` and its projector numerics.

- [ ] **Step 1: Write failing nested-core and compatibility tests**

```python
def test_adaptive_subspace_exposes_nested_fixed_cap_wide_core():
    features = np.diag(np.arange(80, 0, -1, dtype=np.float32))
    result = adaptive_historical_subspace(features, 0.5, 2, 20, wide_max_k=64)
    assert result.wide_core.shape == (80, 64)
    assert result.wide_rank == 64
    np.testing.assert_allclose(
        result.core @ result.core.T,
        result.wide_core[:, : result.k_layer] @ result.wide_core[:, : result.k_layer].T,
        atol=1e-6,
    )

def test_collector_projectors_match_structured_subspaces():
    collector = populated_collector()
    structured = collector.subspaces(0.93, 4, 20, 64)
    projected = collector.projectors(0.93, 4, 20)
    for name in projected:
        torch.testing.assert_close(projected[name], structured[name].projector)
```

- [ ] **Step 2: Run tests and verify RED**

Run: `python -m pytest tests/unit/test_feature_subspaces.py -q`

Expected: failure because wide-core fields and `subspaces()` do not exist.

- [ ] **Step 3: Implement one-SVD structured results**

```python
@dataclass(frozen=True, slots=True)
class HistoricalSubspace:
    core: NDArray[np.float32]
    wide_core: NDArray[np.float32]
    projector: NDArray[np.float32]
    singular_values: NDArray[np.float32]
    k_layer: int
    wide_rank: int

def adaptive_historical_subspace(features, tau, k_min, max_k, wide_max_k=64):
    # Keep the existing validation and one np.linalg.svd call.
    k_layer = energy_rank(singular, tau, k_min, max_k)
    wide_rank = min(int(wide_max_k), right.shape[0])
    if wide_rank < k_layer:
        raise ValueError("wide historical core cannot be narrower than U_k")
    core_fp64 = right[:k_layer].T
    wide_core_fp64 = right[:wide_rank].T
    # Construct the projector from core_fp64 exactly as before.
```

`subspaces()` returns torch tensors for cores/projectors and records narrow and wide ranks. `projectors()` delegates to `subspaces(tau, k_min, max_k, wide_max_k=max_k)` and extracts only projectors so existing methods do not pay for or observe the wider contract.

- [ ] **Step 4: Run focused and regression tests**

Run: `python -m pytest tests/unit/test_feature_subspaces.py tests/unit/test_projectors.py tests/unit/test_wrp.py -q`

Expected: all pass and existing projector arrays remain equal.

- [ ] **Step 5: Commit Task 1 files only**

```bash
git add src/sfor_cl/subspaces/features.py tests/unit/test_feature_subspaces.py
git commit -m "feat: expose nested historical feature cores"
```

### Task 2: Effective-Update Loss Primitive

**Files:**
- Create: `src/sfor_cl/methods/effective_bsr.py`
- Create: `tests/unit/test_effective_bsr.py`

**Interfaces:**
- Produces: `EffectiveUpdateAnchor(a, b, scaling)`, `effective_update_drift(a, b, wide_core, anchor)`, and `effective_update_bsr_loss(layers, weight)`.
- Consumes: A `[rank, in]`, B `[out, rank]`, and wide core `[in, K]`.

- [ ] **Step 1: Write failing formula tests**

```python
def test_effective_update_loss_is_zero_at_anchor():
    anchor = EffectiveUpdateAnchor(a.detach().clone(), b.detach().clone(), 4.0)
    value, raw = effective_update_bsr_loss({"q": (a, b, core, anchor)}, 1.0)
    assert value.item() == pytest.approx(0.0)
    assert raw.item() == pytest.approx(0.0)

def test_effective_update_loss_is_gauge_invariant():
    original = effective_update_drift(a, b, core, anchor)
    scaled_anchor = EffectiveUpdateAnchor(anchor.a / 3, anchor.b * 3, anchor.scaling)
    scaled = effective_update_drift(a / 3, b * 3, core, scaled_anchor)
    torch.testing.assert_close(original, scaled)

def test_effective_update_loss_backpropagates_to_both_factors():
    value, _ = effective_update_bsr_loss(inputs_after_nonzero_drift(), 0.1)
    value.backward()
    assert a.grad is not None and torch.isfinite(a.grad).all() and a.grad.abs().sum() > 0
    assert b.grad is not None and torch.isfinite(b.grad).all() and b.grad.abs().sum() > 0
```

Also monkeypatch `torch.matmul` or use tensor-shape tracing to fail if an intermediate has shape `[out, in]`.

- [ ] **Step 2: Run tests and verify RED**

Run: `python -m pytest tests/unit/test_effective_bsr.py -q`

Expected: import failure because `effective_bsr.py` does not exist.

- [ ] **Step 3: Implement the factorized loss**

```python
@dataclass(frozen=True, slots=True)
class EffectiveUpdateAnchor:
    a: torch.Tensor
    b: torch.Tensor
    scaling: float

def effective_update_drift(a, b, wide_core, anchor):
    current = b.float() @ (a.float() @ wide_core.float())
    initial = anchor.b.float() @ (anchor.a.float() @ wide_core.float())
    return float(anchor.scaling) * (current - initial)

def effective_update_bsr_loss(layers, weight):
    raw = torch.stack([effective_update_drift(*items).square().mean() for items in layers.values()]).mean()
    if not torch.isfinite(raw):
        raise FloatingPointError("effective-update BSR loss is non-finite")
    return raw * float(weight), raw
```

Validate dimensions, positive finite scaling, non-negative finite weight, non-empty later-task layer mappings, and finite anchors/cores.

- [ ] **Step 4: Run focused tests**

Run: `python -m pytest tests/unit/test_effective_bsr.py -q`

Expected: all pass.

- [ ] **Step 5: Commit Task 2 files only**

```bash
git add src/sfor_cl/methods/effective_bsr.py tests/unit/test_effective_bsr.py
git commit -m "feat: add gauge-invariant effective-update BSR loss"
```

### Task 3: BOD-Aware Strategy Composition

**Files:**
- Modify: `src/sfor_cl/methods/effective_bsr.py`
- Modify: `src/sfor_cl/methods/registry.py`
- Test: `tests/unit/test_effective_bsr.py`
- Test: `tests/integration/test_method_resume.py`

**Interfaces:**
- Produces: `EffectiveUpdateBsrStrategy(host, mode, lambda_eff, tau, k_min, max_k, wide_max_k)`.
- Modes: `shared` for Projected LoRA and `task_block` for O-LoRA.

- [ ] **Step 1: Write failing lifecycle tests**

```python
def test_bod_projected_keeps_b_trainable_on_task_two():
    model = _TwoProjectionModel()
    strategy = create_method(
        "bod_projected_lora",
        MethodConfig(name="bod_projected_lora", rank=1),
    )
    context = _context_with_subspaces(model, task_index=1)
    strategy.before_task(context)
    assert all(handle.b.requires_grad for handle in strategy._handles(context))

def test_bod_olora_anchors_only_current_block():
    model, strategy, context, historical = _completed_task_one("bod_olora")
    context.task_index = 1
    context.method_data.update(_identity_subspaces(strategy._handles(context)))
    strategy.before_task(context)
    for handle in strategy._handles(context):
        span = strategy.block_manager.current(handle.name)
        assert strategy.anchors[handle.name].a.shape == handle.a[span.start:span.stop].shape
        assert torch.equal(handle.a[:span.start], historical[handle.name][0])
        assert torch.equal(handle.b[:, :span.start], historical[handle.name][1])

def test_bod_projected_delegates_host_projection_once():
    host = _CountingProjectedHost()
    strategy = EffectiveUpdateBsrStrategy(host, "shared")
    context = _context_with_subspaces(_TwoProjectionModel(), task_index=1)
    _backward_tiny_loss(context.model)
    strategy.project_gradients(context)
    assert host.project_gradient_calls == 1

def test_effective_bsr_uses_shared_wrp_tensor_numerics():
    before = torch.tensor([[1.0, 1.0]])
    raw = torch.tensor([[3.0, 4.0]])
    safe = torch.diag(torch.tensor([1.0, 0.0]))
    expected, _, _ = wrp_tensor(before, raw, safe)
    actual, _, _ = strategy_wrp_result(before, raw, safe)
    torch.testing.assert_close(actual, expected)

def test_effective_bsr_state_round_trip_restores_anchors_and_host():
    strategy = _prepared_bod_olora_strategy()
    restored = create_method(
        "bod_olora", MethodConfig(name="bod_olora", rank=1)
    )
    restored.load_state_dict(strategy.state_dict())
    _assert_equal(restored.state_dict(), strategy.state_dict())
```

The same test file defines the named tiny-model helpers by reusing
`_TwoProjectionModel`, `_assert_equal`, and task-block setup patterns already in
`tests/unit/test_bsr.py` and `tests/integration/test_method_resume.py`. The
helpers complete Task 1 feature capture, build identity nested cores, start Task
2, and expose the exact tensors asserted above.

- [ ] **Step 2: Run tests and verify RED**

Run: `python -m pytest tests/unit/test_effective_bsr.py tests/integration/test_method_resume.py -q`

Expected: failures because the strategy and registry entries do not exist.

- [ ] **Step 3: Implement composition without changing old BSR**

```python
"bod_projected_lora": lambda: EffectiveUpdateBsrStrategy(
    BaseSvdStrategy(), "shared"
),
"bod_olora": lambda: EffectiveUpdateBsrStrategy(
    OLoraStrategy(), "task_block"
),
```

The wrapper delegates all host hooks. On later tasks it reads `historical_subspaces`, applies initial current-block WRP only for task-block mode, snapshots detached CPU anchors after initialization, computes host loss then effective BSR loss, delegates host gradient projection exactly once, captures A before each step, and uses the shared `wrp_tensor()` after the host step. It never freezes shared B. It stores host state, anchors, parameters, and WRP diagnostics.

- [ ] **Step 4: Run lifecycle and old-BSR regressions**

Run: `python -m pytest tests/unit/test_effective_bsr.py tests/unit/test_bsr.py tests/integration/test_method_resume.py -q`

Expected: all pass, including existing SFOR/old-BSR tests.

- [ ] **Step 5: Commit Task 3 files only**

```bash
git add src/sfor_cl/methods/effective_bsr.py src/sfor_cl/methods/registry.py tests/unit/test_effective_bsr.py tests/integration/test_method_resume.py
git commit -m "feat: compose BOD-aware Projected LoRA and O-LoRA"
```

### Task 4: Configuration, Provenance, Runner State, And Audit

**Files:**
- Modify: `src/sfor_cl/config/schema.py`
- Modify: `src/sfor_cl/config/validate.py`
- Modify: `src/sfor_cl/methods/provenance.py`
- Modify: `src/sfor_cl/training/runner.py`
- Create: `configs/method/bod_projected_lora.yaml`
- Create: `configs/method/bod_olora.yaml`
- Test: `tests/unit/test_config.py`
- Test: `tests/unit/test_protocol_audit.py`
- Test: `tests/integration/test_method_resume.py`

**Interfaces:**
- Adds `MethodConfig.bsr_effective_weight: float = 1.0` and `bsr_wide_max_k: int = 64`.
- Adds both method IDs to registered methods, provenance, feature-collector routing, and checkpoint runtime state.

- [ ] **Step 1: Write failing config/audit/resume tests**

Tests require non-negative finite `bsr_effective_weight`, `bsr_wide_max_k > max_k`, exact paper labels, feature collector restoration for both IDs, persisted structured subspaces, BSR loss components, narrow/wide ranks, and optimizer-state-byte accounting.

- [ ] **Step 2: Run tests and verify RED**

Run: `python -m pytest tests/unit/test_config.py tests/unit/test_protocol_audit.py tests/integration/test_method_resume.py -q`

Expected: missing fields, IDs, and audit data.

- [ ] **Step 3: Implement configuration and runner wiring**

```yaml
name: bod_projected_lora
rank: 8
alpha: 32
dropout: 0.1
target_modules: [q_proj, v_proj]
tau: 0.93
k_min: 4
max_k: 20
wrp: true
freeze_b: false
gradient_projection: true
bsr_effective_weight: 1.0
bsr_wide_max_k: 64
```

`bod_olora.yaml` uses the same BSR fields and `orthogonality_weight: 0.5`.
Runner state stores `historical_subspaces` and collector samples; stage audit adds weighted/unweighted BSR loss means, wide ranks, band widths, optimizer-state bytes, and existing WRP diagnostics. Restored runs fail if later-task cores or anchors are absent.

- [ ] **Step 4: Run focused and tiny integration tests**

Run: `python -m pytest tests/unit/test_config.py tests/unit/test_protocol_audit.py tests/unit/test_effective_bsr.py tests/integration/test_method_resume.py tests/integration/test_adapted_methods_tiny.py -q`

Expected: all pass.

- [ ] **Step 5: Commit only clean Task 4 files**

Stage only owned files. If `test_protocol_audit.py` overlaps pre-existing user changes, leave it uncommitted and record the overlap instead of staging unrelated hunks.

### Task 5: Isolated Validation And Extension Grid

**Files:**
- Create: `src/sfor_cl/runtime/bod_bsr_experiments.py`
- Create: `configs/experiment/revision/bod_bsr_v1.yaml`
- Create: `tests/unit/test_bod_bsr_experiments.py`
- Modify only if cleanly separable: `src/sfor_cl/runtime/validation_selection.py`

**Interfaces:**
- Produces: frozen candidate grid `(0.01, 0.1, 1.0, 10.0)`, two 4B/Order-1/seed-42 validation series, two gate cells, four fresh host-anchor cells, and the 36-cell extension grid.
- Uses namespace `bod_bsr_v1` and refuses a full-grid launch without an explicit allow flag.

- [ ] **Step 1: Write failing grid/lock tests**

```python
def test_bod_validation_has_equal_predeclared_four_candidate_budget():
    expected = ({"bsr_effective_weight": 0.01}, {"bsr_effective_weight": 0.1},
                {"bsr_effective_weight": 1.0}, {"bsr_effective_weight": 10.0})
    assert BOD_VALIDATION_GRIDS["bod_projected_lora"] == expected
    assert BOD_VALIDATION_GRIDS["bod_olora"] == expected

def test_bod_gate_uses_v3_full_free_generation_protocol():
    for cell in expand_bod_gate_cells():
        config = cell.compose()
        assert config.benchmark.name == "official_cl_benchmark_v3"
        assert config.evaluation.decoding == "free_greedy"
        assert all(task.test_samples == 7_600 for task in config.benchmark.tasks)

def test_bod_extension_is_exactly_36_cells():
    cells = expand_bod_extension_cells(allow_full_grid=True)
    assert len(cells) == 36
    assert {cell.method for cell in cells} == {"bod_projected_lora", "bod_olora"}

def test_bod_extension_requires_explicit_full_grid_confirmation():
    with pytest.raises(PermissionError, match="explicit confirmation"):
        expand_bod_extension_cells(allow_full_grid=False)

def test_bod_lock_binds_complete_evidence_and_deployment():
    lock = build_bod_selection_lock(complete_candidate_records())
    tampered = copy.deepcopy(lock)
    tampered["methods"]["bod_olora"]["candidates"][0]["score"] += 0.01
    with pytest.raises(ValueError, match="contract hash"):
        validate_bod_selection_lock(tampered)
```

- [ ] **Step 2: Run tests and verify RED**

Run: `python -m pytest tests/unit/test_bod_bsr_experiments.py -q`

Expected: module import failure.

- [ ] **Step 3: Implement isolated orchestration**

The new module composes existing official-v3 presets and emits deterministic cells. It rejects old `olora_bsr`/`sd_lora_bsr` run roots, requires a new deployment identity, binds all four validation scores and selected candidate into its own lock, and checks cross-cohort protocol/asset/shared-axis equivalence without requiring equal deployment commits.

- [ ] **Step 4: Run grid tests and dry runs**

Run: `python -m pytest tests/unit/test_bod_bsr_experiments.py tests/unit/test_revision_protocol.py tests/unit/test_slice_runner.py -q`

Expected: all pass. Dry-run output reports 8 validation cells, 2 gates, 4 anchors, and 36 extension cells without executing them.

- [ ] **Step 5: Commit Task 5 files without absorbing dirty main-grid edits**

Stage new files and only separable changes. Do not stage the current unrelated revision-main migration changes.

### Task 6: Verification, Deployment, Validation, And Gates

**Files:**
- Update after evidence exists: `reports/baseline_fidelity/bod_projected_lora.md`
- Update after evidence exists: `reports/baseline_fidelity/bod_olora.md`
- Create: `reports/bod_bsr_v1/stage_report_en.md`
- Create: `reports/bod_bsr_v1/stage_report_zh.md`

**Interfaces:**
- Consumes the completed implementation and frozen validation grid.
- Produces auditable local/remote test evidence, validation lock, two gate results, host anchors, and bilingual reports.

- [ ] **Step 1: Run full local verification**

Run: `python -m pytest -q`

Expected: complete suite passes. If local dependencies are absent, record the exact collection error and continue only after the remote complete suite passes.

- [ ] **Step 2: Audit and deploy a clean archive**

Record commit SHA, tree SHA, archive SHA-256, protocol hash, asset hash, and clean/dirty status. Deploy to a new remote directory such as `/home/znsoft/my_first_formal_repo_bod_bsr_v1`. Recompute hashes on the remote before running tests.

- [ ] **Step 3: Run complete remote pytest and dry-run checks**

Use `/home/znsoft/office/office_env/bin/python`. Require the complete test suite, official prompt/data goldens, configuration validation, and extension dry runs to pass.

- [ ] **Step 4: Run the frozen 8-cell validation budget**

Use only currently idle allowed GPUs, one training cell per GPU, without stopping unrelated processes. Check progress about every 20 minutes, not continuously. Build and integrity-check the `bod_bsr_v1` selection lock after all eight cells finish.

- [ ] **Step 5: Run two method gates and fresh host anchors**

Run Qwen3-4B/Order-1/seed-42 with full 76,000 staged predictions for both new methods. Run fresh O-LoRA and Projected LoRA anchors from the same deployment. Stop expansion on non-finite values, broken WRP, changed historical blocks, missing audit data, reference leakage, or resume mismatch.

- [ ] **Step 6: Produce bilingual evidence report**

Report complete matrices, AA/LA/BWT/FM, illegal rates, losses, BOD probes, validation evidence, train/eval/GPU time, optimizer steps, examples, peak memory, trainable/stored parameters, optimizer-state bytes, SVD costs, commit/deployment/run paths, and differences from hosts. Do not claim SOTA from gates.

- [ ] **Step 7: Stop before the 36-cell extension**

Present the gate evidence and estimated extension duration. Launch the 36 cells only after explicit user confirmation.
