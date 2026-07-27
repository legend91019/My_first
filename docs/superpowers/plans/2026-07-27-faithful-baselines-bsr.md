# Faithful Continual-LoRA Baselines and BSR Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver a fair, auditable 14-method causal-LM main-table runner with faithful existing baselines, explicit InfLoRA/CL-LoRA/SD-LoRA adaptations, GORP, and composable BSR variants.

**Architecture:** The shared runner owns task-local optimization, budgets, evaluation, persistence, and audit records. Independent strategy classes own only paper-specific state and transformations; task-block LoRA and masked feature routing are reusable model services, while BSR wraps a host strategy through an explicit composition contract.

**Tech Stack:** Python 3.10+, PyTorch, Transformers, PEFT, Hydra/OmegaConf, NumPy, pytest.

## Global Constraints

- Work only in `D:/Desktop/Research/my_first/my_first_formal`; do not access or modify the A100 server.
- Preserve the pre-existing uncommitted change in `tests/smoke/test_cli.py`.
- Main-table shared settings remain rank 8, alpha 16, dropout 0.05, Q/V targets, one epoch, effective batch size 8, bf16 on GPU, and the approved task/order/seed grid.
- Recreate optimizer and scheduler at every task boundary; no momentum or scheduler progress crosses tasks.
- Use equal optimizer-step budgets; Replay-5% replaces examples and never appends steps.
- Never tune on test metrics or silently change batch size, rank, epochs, data size, learning rate, target modules, or method definitions.
- Label SD-LoRA, InfLoRA, and CL-LoRA rows as causal-LM adaptations in manifests and reports.
- Pin all official-source provenance to the commits listed in `docs/superpowers/specs/2026-07-27-faithful-baselines-bsr-design.md`.
- Every task follows red-green-refactor TDD and ends with the listed focused tests plus a commit containing only that task.

---

## File Map

### Shared protocol

- Modify `src/sfor_cl/methods/base.py`: declare task lifecycle, custom backward, optimizer creation, and audit hooks.
- Modify `src/sfor_cl/training/engine.py`: build optimizer/scheduler per task and track task-local steps.
- Modify `src/sfor_cl/training/runner.py`: provide task runtimes, fixed-budget datasets, method callbacks, audit values, and resume wiring.
- Create `src/sfor_cl/training/audit.py`: typed per-task protocol and resource audit records.
- Modify `src/sfor_cl/runtime/manifest.py`: atomic manifest updates and completed-stage discovery.

### Adapter and subspace services

- Modify `src/sfor_cl/models/adapters.py`: expose base weights and remove obsolete optimizer-state migration from task expansion.
- Create `src/sfor_cl/models/task_blocks.py`: task-block boundaries, expansion, masks, immutable snapshots, and effective updates.
- Create `src/sfor_cl/models/block_mixture.py`: differentiable per-block normalized/gated forwards for SD-LoRA and CL-LoRA.
- Modify `src/sfor_cl/subspaces/features.py`: attention-mask-aware token collection and finite-data checks.
- Create `src/sfor_cl/subspaces/dual_gpm.py`: InfLoRA DualGPM state and update equations.

### Methods

- Modify `src/sfor_cl/methods/replay.py`, `ewc.py`, `lwf.py`, `olora.py`, `n_lora.py`, `base_svd.py`, and `sfor.py`.
- Replace `src/sfor_cl/methods/sd_lora.py`.
- Create `src/sfor_cl/methods/inflora.py`, `cl_lora.py`, `gorp.py`, `bsr.py`, and `provenance.py`.
- Modify `src/sfor_cl/methods/registry.py`.

### Configuration, recipes, reporting, and tests

- Modify `src/sfor_cl/config/schema.py`, `validate.py`, `models/factory.py`, `runtime/revision_experiments.py`, and reporting loaders/tables.
- Create method YAMLs for `replay_5pct`, `inflora`, `cl_lora`, `gorp`, `olora_bsr`, and `sd_lora_bsr`; update `sd_lora.yaml` and `sfor.yaml`.
- Add focused tests under `tests/unit/` and integration coverage under `tests/integration/`.
- Update `docs/methods.md`, `docs/baseline_lineage.md`, `docs/standard_protocol.md`, and `docs/revision_experiments.md`.

---

### Task 1: Task-Local Optimizer and Scheduler Lifecycle

**Files:**
- Modify: `src/sfor_cl/methods/base.py`
- Modify: `src/sfor_cl/training/engine.py`
- Modify: `src/sfor_cl/training/runner.py`
- Modify: `src/sfor_cl/models/adapters.py`
- Test: `tests/unit/test_optimizer_steps.py`
- Test: `tests/unit/test_revision_protocol.py`

**Interfaces:**
- Produces: `TaskRuntime(optimizer, scheduler, planned_steps)`.
- Produces: `EngineCallbacks.build_task_runtime(context, planned_steps)`.
- Produces: `MethodStrategy.backward(loss, context, divisor)` and `MethodStrategy.build_optimizer(parameters, trainer_config)`.
- Produces: `EngineContext.task_optimizer_step`, `planned_task_steps`, and `sequence_optimizer_step`.

- [ ] **Step 1: Write failing lifecycle tests**

Add tests that construct two tasks and record object identities and LR traces:

```python
def test_optimizer_and_scheduler_are_recreated_for_every_task() -> None:
    events: list[tuple[str, int, int]] = []
    runtimes: list[TaskRuntime] = []

    def build(context: EngineContext, planned: int) -> TaskRuntime:
        runtime = TaskRuntime(FakeOptimizer([]), FakeScheduler([]), planned)
        runtimes.append(runtime)
        events.append((context.task_name, id(runtime.optimizer), planned))
        return runtime

    engine = ContinualEngine(
        tasks=("task_a", "task_b"),
        strategy=RecordingStrategy([]),
        callbacks=EngineCallbacks(
            batches=lambda task, epoch: (0, 1, 2),
            planned_steps=lambda task: 2,
            build_task_runtime=build,
            loss=lambda task, batch: FakeLoss([]),
            save_stage=lambda context: None,
            evaluate_stage=lambda context: None,
        ),
        accumulation=2,
        epochs=1,
    )
    context = engine.run()

    assert len({id(item.optimizer) for item in runtimes}) == 2
    assert [item[2] for item in events] == [2, 2]
    assert context.sequence_optimizer_step == 4
    assert context.task_optimizer_step == 2
```

Also assert event ordering is `before_task`, runtime construction, backward,
gradient hooks, optimizer step, scheduler step, `after_task`.

- [ ] **Step 2: Run the focused tests and verify the old shared-runtime API fails**

Run: `python -m pytest tests/unit/test_optimizer_steps.py tests/unit/test_revision_protocol.py -q`

Expected: FAIL because `TaskRuntime`, new callback fields, and task-local counters do not exist.

- [ ] **Step 3: Add the task-runtime interfaces**

Implement these exact dataclasses and default strategy methods:

```python
@dataclass(slots=True)
class TaskRuntime:
    optimizer: Any
    scheduler: Any
    planned_steps: int


class NoOpStrategy:
    def backward(self, loss: Any, context: Any, divisor: int) -> None:
        del context
        (loss / divisor).backward()

    def build_optimizer(self, parameters: Iterable[Any], config: Any) -> Any:
        return build_adamw(parameters, config)
```

`ContinualEngine.run()` must call `strategy.before_task(context)` before runtime
construction, assign the fresh optimizer to `context.optimizer`, reset
`task_optimizer_step` to zero, and increment both counters only after a real
optimizer step. It must raise if executed task steps differ from
`TaskRuntime.planned_steps`.

- [ ] **Step 4: Refactor the runner runtime factory**

Remove sequence-wide optimizer/scheduler creation. For each task use:

```python
def build_task_runtime(context: EngineContext, planned_steps: int) -> TaskRuntime:
    parameters = tuple(p for p in model.parameters() if p.requires_grad)
    if not parameters:
        raise RuntimeError(f"no trainable parameters for task {context.task_name}")
    optimizer = strategy.build_optimizer(parameters, config.trainer)
    scheduler = (
        build_linear_scheduler(optimizer, planned_steps)
        if config.trainer.scheduler == "linear"
        else ConstantScheduler()
    )
    return TaskRuntime(optimizer, scheduler, planned_steps)
```

Change rank/block expansion helpers so they run before optimizer construction
and do not migrate stale optimizer state. Stage checkpoints serialize
`context.optimizer` and the current scheduler, never a closed-over sequence
optimizer.

- [ ] **Step 5: Run focused and regression tests**

Run: `python -m pytest tests/unit/test_optimizer_steps.py tests/unit/test_revision_protocol.py tests/unit/test_methods.py -q`

Expected: PASS, with two distinct optimizer identities and identical planned
step counts for equal-sized tasks.

- [ ] **Step 6: Commit**

```bash
git add src/sfor_cl/methods/base.py src/sfor_cl/training/engine.py src/sfor_cl/training/runner.py src/sfor_cl/models/adapters.py tests/unit/test_optimizer_steps.py tests/unit/test_revision_protocol.py
git commit -m "fix: reset optimizer and scheduler per task"
```

### Task 2: Fixed-Budget Replay, Exact EWC, and Audited LwF

**Files:**
- Create: `src/sfor_cl/training/replay_dataset.py`
- Modify: `src/sfor_cl/methods/replay.py`
- Modify: `src/sfor_cl/methods/ewc.py`
- Modify: `src/sfor_cl/methods/lwf.py`
- Modify: `src/sfor_cl/methods/registry.py`
- Modify: `src/sfor_cl/training/runner.py`
- Modify: `src/sfor_cl/config/schema.py`
- Modify: `src/sfor_cl/config/validate.py`
- Create: `configs/method/replay_5pct.yaml`
- Test: `tests/unit/test_anchor_baselines.py`
- Modify: `tests/unit/test_revision_protocol.py`

**Interfaces:**
- Produces: `FixedBudgetReplayDataset(current, memory, fraction, seed, task_index)`.
- Produces: `ReplayRecord(task_name, tokenized)` and deterministic reservoir state.
- Produces: `EwcState.sample_count` and `LwfDiagnostics` values in `context.method_data`.

- [ ] **Step 1: Write failing fairness/formula tests**

```python
def test_replay_replaces_exactly_five_percent_without_changing_length() -> None:
    current = [{"id": i} for i in range(2000)]
    memory = [{"id": 10_000 + i} for i in range(500)]
    mixed = FixedBudgetReplayDataset(current, memory, 0.05, 42, 1)
    assert len(mixed) == 2000
    assert mixed.replacement_count == 100
    assert sum(row["id"] >= 10_000 for row in mixed) == 100


def test_ewc_uses_lambda_over_two_and_records_examples() -> None:
    state = EwcState(
        means={"p": np.array([0.0], np.float32)},
        fisher={"p": np.array([2.0], np.float32)},
        sample_count=100,
    )
    strategy = EwcStrategy(weight=10.0)
    strategy.states = [state]
    value = strategy.torch_penalty({"p": torch.tensor([3.0])})
    assert value.item() == pytest.approx(90.0)
    assert strategy.state_dict()["states"][0]["sample_count"] == 100
```

Add a LwF test that checks teacher parameters are cloned before Task 2, teacher
forward runs in eval/no-grad, target-token masking is applied, and diagnostics
contain CE, raw KL, weighted KL, and ratio.

- [ ] **Step 2: Verify the current append-replay and EWC convention fail**

Run: `python -m pytest tests/unit/test_anchor_baselines.py tests/unit/test_revision_protocol.py -q`

Expected: FAIL because replay currently appends 500 samples, EWC omits the
one-half factor/sample count, and LwF does not emit the required diagnostics.

- [ ] **Step 3: Implement deterministic fixed-budget replacement**

`FixedBudgetReplayDataset` must choose
`round(len(current) * fraction)` unique replacement indices using
`random.Random(seed + task_index)`, choose memory indices with the same RNG,
preserve dataset length, and expose `replacement_count` and
`replacement_indices`. Use fraction `0.05` for `replay_5pct`; keep capacity 500
as reservoir storage, not as per-task training volume.

Store tokenized examples in the reservoir only after each task. Restore the
reservoir RNG with `random.Random(seed)` followed by `setstate(saved_state)` so
resume produces identical replacements.

- [ ] **Step 4: Implement exact EWC and LwF accounting**

Change the EWC penalty to:

```python
return total * (self.weight / 2.0)
```

The Fisher estimator must slice batches into individual examples and stop when
`seen_examples == fisher_samples`; divide accumulated squared gradients by
`seen_examples` and store that count. LwF must compute KL only where shifted
labels are not `-100`, retain `T**2`, and write finite scalar diagnostics for
every optimizer group. Set the main EWC Fisher budget to 100 examples, matching
the audited earlier implementation; the validation sweep changes lambda but not
the Fisher budget.

- [ ] **Step 5: Run focused tests**

Run: `python -m pytest tests/unit/test_anchor_baselines.py tests/unit/test_revision_protocol.py -q`

Expected: PASS; a 2000-row task has 100 replay replacements and unchanged
optimizer-step count.

- [ ] **Step 6: Commit**

```bash
git add src/sfor_cl/training/replay_dataset.py src/sfor_cl/methods/replay.py src/sfor_cl/methods/ewc.py src/sfor_cl/methods/lwf.py src/sfor_cl/methods/registry.py src/sfor_cl/training/runner.py src/sfor_cl/config/schema.py src/sfor_cl/config/validate.py configs/method/replay_5pct.yaml tests/unit/test_anchor_baselines.py tests/unit/test_revision_protocol.py
git commit -m "fix: equalize anchor baseline budgets"
```

### Task 3: Auditable Task-Block LoRA, O-LoRA, and N-LoRA

**Files:**
- Create: `src/sfor_cl/models/task_blocks.py`
- Modify: `src/sfor_cl/models/adapters.py`
- Modify: `src/sfor_cl/methods/olora.py`
- Modify: `src/sfor_cl/methods/n_lora.py`
- Test: `tests/unit/test_task_blocks.py`
- Test: `tests/unit/test_olora_fidelity.py`

**Interfaces:**
- Produces: `BlockSpan(start: int, stop: int, task_index: int)`.
- Produces: `TaskBlockManager.begin_task(model, task_index, rank, initializer)`.
- Produces: `TaskBlockManager.current(handle_name)` and `snapshot_history(model)`.
- Produces: `effective_update(handle, span) -> Tensor`.

- [ ] **Step 1: Write failing block and official-formula tests**

```python
def test_concatenated_blocks_equal_sum_of_effective_updates() -> None:
    a = torch.tensor([[1., 2.], [3., 4.]])
    b = torch.tensor([[5., 6.], [7., 8.]])
    spans = (BlockSpan(0, 1, 0), BlockSpan(1, 2, 1))
    expected = sum(b[:, s.start:s.stop] @ a[s.start:s.stop] for s in spans)
    assert torch.equal(b @ a, expected)


def test_olora_penalty_matches_official_absolute_gram() -> None:
    historical = torch.tensor([[1., -2.]])
    current = torch.tensor([[3., 4.]])
    assert olora_penalty(historical, current).item() == 5.0
```

Add tests that backpropagate through two blocks and assert historical A/B grads
are exactly zero, current A/B grads are nonzero, and historical tensors remain
bitwise equal after an optimizer step. Add a Projected LoRA test that asserts
only A gradients are right-projected while B remains trainable and receives an
unmodified nonzero gradient.

- [ ] **Step 2: Run and verify failure**

Run: `python -m pytest tests/unit/test_task_blocks.py tests/unit/test_olora_fidelity.py -q`

Expected: FAIL because block boundaries do not exist and O-LoRA uses a squared
Frobenius penalty.

- [ ] **Step 3: Implement the block manager**

`TaskBlockManager.begin_task` expands each PEFT A/B pair before optimizer
creation, appends one `BlockSpan`, and installs gradient hooks that zero A rows
and B columns before the current span. Task 1 records the existing rank as its
first span. `snapshot_history` stores CPU clones and
`assert_history_unchanged` uses `torch.equal`, raising with the layer and block
index on mutation.

`effective_update` returns:

```python
scale = float(handle.layer.scaling[handle.adapter_name])
return (handle.b[:, span.start:span.stop] @ handle.a[span.start:span.stop]) * scale
```

- [ ] **Step 4: Correct O-LoRA and confirm N-LoRA orientation**

Use this O-LoRA loss without normalization or squaring:

```python
def olora_penalty(historical_a: Tensor, current_a: Tensor) -> Tensor:
    if historical_a.numel() == 0:
        return current_a.new_zeros(())
    return (historical_a @ current_a.T).abs().sum()
```

N-LoRA must apply L1 to the current `B @ A` after the common LoRA scale and
must never include historical columns. Preserve official initialization and
default coefficient in config provenance.

- [ ] **Step 5: Run focused and existing method tests**

Run: `python -m pytest tests/unit/test_task_blocks.py tests/unit/test_olora_fidelity.py tests/unit/test_methods.py tests/unit/test_lora_adapter.py -q`

Expected: PASS with bitwise frozen history and exact official penalties.

- [ ] **Step 6: Commit**

```bash
git add src/sfor_cl/models/task_blocks.py src/sfor_cl/models/adapters.py src/sfor_cl/methods/olora.py src/sfor_cl/methods/n_lora.py tests/unit/test_task_blocks.py tests/unit/test_olora_fidelity.py
git commit -m "fix: align task-block LoRA baselines"
```

### Task 4: Masked Feature Routing and DualGPM

**Files:**
- Modify: `src/sfor_cl/subspaces/features.py`
- Create: `src/sfor_cl/subspaces/dual_gpm.py`
- Modify: `src/sfor_cl/training/runner.py`
- Test: `tests/unit/test_feature_subspaces.py`
- Create: `tests/unit/test_dual_gpm.py`

**Interfaces:**
- Produces: `HistoricalFeatureCollector.set_attention_mask(mask)`.
- Produces: `DualGpmLayerState(basis, mode)` and `DualGpmBank`.
- Produces: `DualGpmBank.route_current(features, rank)` and `update(features, threshold)`.

- [ ] **Step 1: Write failing padding and DualGPM tests**

```python
def test_feature_collector_excludes_padding_tokens() -> None:
    collector = HistoricalFeatureCollector(sample_budget_per_layer=8)
    collector.set_attention_mask(torch.tensor([[1, 1, 0]]))
    values = torch.tensor([[[1., 0.], [0., 1.], [99., 99.]]])
    collector.capture("layer", values)
    assert torch.equal(torch.cat(collector.samples["layer"]), values[0, :2])


def test_dual_gpm_switches_to_retain_representation_above_half_dimension() -> None:
    state = update_dual_gpm(None, np.diag([4., 3., 2., 1.]), threshold=0.95)
    assert state.mode == "retain"
    assert state.basis.shape[1] <= state.basis.shape[0] // 2
```

Add deterministic comparisons for the official remove update
`R - M M.T R`, retain update `M M.T R`, threshold interpolation, and zero-energy
failure.

- [ ] **Step 2: Verify failure**

Run: `python -m pytest tests/unit/test_feature_subspaces.py tests/unit/test_dual_gpm.py -q`

Expected: FAIL because the collector currently flattens padding and DualGPM is
not implemented.

- [ ] **Step 3: Implement masked collection**

Store the current 2-D attention mask on the collector. In each pre-forward hook,
reshape features and mask together, select only mask value 1, enforce matching
batch/sequence dimensions, enforce finite values, and then apply the remaining
per-layer sample budget. Clear the current mask after each model forward.

- [ ] **Step 4: Implement the official DualGPM state transition**

Use float64 SVD for state construction. In remove mode, SVD the component not
represented by the historical basis and append directions until the cumulative
energy reaches the task threshold. In retain mode, SVD the represented
component and remove directions while retained complement energy satisfies the
threshold. If a remove basis exceeds half the input dimension, replace it with
its orthogonal complement and switch to retain mode. Return float32 bases after
checking finite values and orthogonality error below `1e-4`.

- [ ] **Step 5: Run focused tests**

Run: `python -m pytest tests/unit/test_feature_subspaces.py tests/unit/test_dual_gpm.py tests/unit/test_projectors.py -q`

Expected: PASS, with padding excluded and deterministic retain/remove state.

- [ ] **Step 6: Commit**

```bash
git add src/sfor_cl/subspaces/features.py src/sfor_cl/subspaces/dual_gpm.py src/sfor_cl/training/runner.py tests/unit/test_feature_subspaces.py tests/unit/test_dual_gpm.py
git commit -m "feat: add masked DualGPM routing"
```

### Task 5: Faithful SD-LoRA Causal-LM Adaptation

**Files:**
- Create: `src/sfor_cl/models/block_mixture.py`
- Replace: `src/sfor_cl/methods/sd_lora.py`
- Modify: `configs/method/sd_lora.yaml`
- Modify: `src/sfor_cl/methods/registry.py`
- Test: `tests/unit/test_sd_lora.py`
- Test: `tests/integration/test_adapted_methods_tiny.py`

**Interfaces:**
- Produces: `BlockMixtureController(handle, spans, historical_gates, current_gate)`.
- Produces: `SdLoraStrategy` with task-block and gate state dictionaries.

- [ ] **Step 1: Write failing direction/magnitude tests**

```python
def test_sd_lora_normalizes_historical_directions_but_not_current_block() -> None:
    x = torch.tensor([[1., 2.]])
    old_a = torch.tensor([[3., 0.]])
    old_b = torch.tensor([[4.], [0.]])
    new_a = torch.tensor([[0., 1.]])
    new_b = torch.tensor([[0.], [2.]])
    actual = sd_mixture_delta(
        x, [(old_a, old_b, torch.tensor(0.8))],
        (new_a, new_b, torch.tensor(0.8)), scale=2.0,
    )
    old = 0.8 * F.linear(F.linear(x, old_a), old_b) / 12.0
    new = 0.8 * F.linear(F.linear(x, new_a), new_b)
    assert torch.allclose(actual, 2.0 * (old + new))
```

Add tests for gate initialization `0.8`, historical block freezing, gate
serialization, and a real forward hook whose output equals base output plus the
manual mixture.

- [ ] **Step 2: Verify the placeholder fails**

Run: `python -m pytest tests/unit/test_sd_lora.py -q`

Expected: FAIL because current `SdLoraStrategy` only exposes an unused gradient
mask attribute.

- [ ] **Step 3: Implement the differentiable block mixture**

Register one controller module under each target PEFT layer so gate parameters
appear in `model.named_parameters()`. Its forward hook subtracts the layer's
ordinary concatenated LoRA delta and adds:

```python
historical_delta = sum(
    gate * block_delta / (a.norm() * b.norm()).clamp_min(1e-12)
    for a, b, gate in historical
)
current_delta = current_gate * block_delta_current
return output - default_delta + scale * (historical_delta + current_delta)
```

Use the configured PEFT dropout input consistently for default and replacement
deltas. Raise on zero/non-finite norms or gates.

- [ ] **Step 4: Implement SD-LoRA lifecycle**

At each task create a rank-8 block, freeze all history, create the current gate,
and retain prior gates as trainable magnitude parameters as in the official
implementation. At consolidation, mark the current block historical so its
direction is normalized on subsequent tasks. Persist spans and gate tensors.

- [ ] **Step 5: Run focused and tiny integration tests**

Run: `python -m pytest tests/unit/test_sd_lora.py tests/integration/test_adapted_methods_tiny.py -q`

Expected: PASS; the tiny model performs one optimizer step with nonzero current
block and gate gradients while historical A/B remain unchanged.

- [ ] **Step 6: Commit**

```bash
git add src/sfor_cl/models/block_mixture.py src/sfor_cl/methods/sd_lora.py configs/method/sd_lora.yaml src/sfor_cl/methods/registry.py tests/unit/test_sd_lora.py tests/integration/test_adapted_methods_tiny.py
git commit -m "feat: adapt faithful SD-LoRA to causal LM"
```

### Task 6: InfLoRA Causal-LM Adaptation

**Files:**
- Create: `src/sfor_cl/methods/inflora.py`
- Create: `configs/method/inflora.yaml`
- Modify: `src/sfor_cl/config/schema.py`
- Modify: `src/sfor_cl/config/validate.py`
- Modify: `src/sfor_cl/methods/registry.py`
- Modify: `src/sfor_cl/training/runner.py`
- Test: `tests/unit/test_inflora.py`
- Modify: `tests/integration/test_adapted_methods_tiny.py`

**Interfaces:**
- Consumes: `TaskBlockManager`, masked task-feature callback, and `DualGpmBank`.
- Produces: `InfLoraStrategy` and per-layer DualGPM diagnostics.

- [ ] **Step 1: Write failing InfLoRA invariant tests**

```python
def test_inflora_initializes_a_from_routed_feature_svd_and_freezes_it() -> None:
    features = torch.tensor([[3., 0., 0.], [0., 2., 0.], [0., 0., 1.]])
    a = inflora_a_initialization(features, rank=2, projector=torch.eye(3))
    assert torch.allclose(a @ a.T, torch.eye(2), atol=1e-5)
    assert torch.allclose(a.abs(), torch.eye(3)[:2].abs(), atol=1e-5)
```

Add a two-task test asserting current A has `requires_grad=False`, current B has
`requires_grad=True`, historical blocks are frozen, cumulative forward includes
both blocks, threshold follows
`lambda_start + (lambda_end-lambda_start)*task_index/total_tasks`, and state
round-trips exactly.

- [ ] **Step 2: Verify failure**

Run: `python -m pytest tests/unit/test_inflora.py -q`

Expected: FAIL because no InfLoRA strategy/config exists.

- [ ] **Step 3: Implement routed A initialization**

For Task 1, take the leading right singular vectors of current masked features.
For later tasks, route features through the layer's DualGPM remove or retain
operator before SVD. Copy the leading `rank` right vectors into current A,
divide by `sqrt(3)` to preserve the official initialization scale, zero current
B, freeze every A row, and train only current B columns.

- [ ] **Step 4: Implement DualGPM lifecycle and runner callback**

Expose a runner callback that performs a deterministic eval/no-grad pass over
the current task, sets attention masks before each forward, and returns bounded
per-layer token samples. Collect once before training for A initialization and
once after training for the official state update. Record both passes, selected
ranks, modes, thresholds, SVD counts, and matrix shapes.

- [ ] **Step 5: Run focused and integration tests**

Run: `python -m pytest tests/unit/test_inflora.py tests/unit/test_dual_gpm.py tests/integration/test_adapted_methods_tiny.py -q`

Expected: PASS with fixed A, trainable B, cumulative task blocks, and finite
DualGPM diagnostics.

- [ ] **Step 6: Commit**

```bash
git add src/sfor_cl/methods/inflora.py configs/method/inflora.yaml src/sfor_cl/config/schema.py src/sfor_cl/config/validate.py src/sfor_cl/methods/registry.py src/sfor_cl/training/runner.py tests/unit/test_inflora.py tests/integration/test_adapted_methods_tiny.py
git commit -m "feat: add InfLoRA causal LM adaptation"
```

### Task 7: CL-LoRA Causal-LM Adaptation

**Files:**
- Create: `src/sfor_cl/methods/cl_lora.py`
- Create: `configs/method/cl_lora.yaml`
- Modify: `src/sfor_cl/methods/base.py`
- Modify: `src/sfor_cl/config/schema.py`
- Modify: `src/sfor_cl/config/validate.py`
- Modify: `src/sfor_cl/methods/registry.py`
- Modify: `src/sfor_cl/training/runner.py`
- Test: `tests/unit/test_cl_lora.py`
- Modify: `tests/integration/test_adapted_methods_tiny.py`

**Interfaces:**
- Produces: `split_transformer_layers(names) -> (general, specific)`.
- Produces: `ClLoraStrategy.backward(loss, context, divisor)`.
- Consumes: runner-provided masked token KL closure and task-block manager.

- [ ] **Step 1: Write failing structure and gradient tests**

```python
def test_cl_lora_splits_depth_into_shared_and_specific_halves() -> None:
    names = tuple(f"model.layers.{i}.self_attn.q_proj" for i in range(8))
    general, specific = split_transformer_layers(names)
    assert general == names[:4]
    assert specific == names[4:]


def test_cl_lora_importance_weights_are_row_normalized() -> None:
    previous_b = torch.tensor([[3., 4.], [0., 2.]])
    weights = shared_gradient_weights(previous_b)
    assert weights.mean().item() == pytest.approx(1.0)
    assert torch.all(weights > 0)
```

Add tests for fixed orthogonal PEFT A on general layers, trainable PEFT B,
task-specific blocks on the second half, Q/V-only targets, component-weight
orthogonality, teacher snapshot timing, masked token KL, and one optimizer step
per accumulation group.

- [ ] **Step 2: Verify failure**

Run: `python -m pytest tests/unit/test_cl_lora.py -q`

Expected: FAIL because CL-LoRA does not exist and the strategy protocol lacks
its separate-gradient backward path.

- [ ] **Step 3: Implement shared/specific topology**

Sort target layers by numeric transformer depth and split at
`ceil(layer_count / 2)`. On general layers, initialize PEFT A from a deterministic
QR basis, freeze A, and train B continuously. On specific layers, append one
rank-8 task block and freeze history. Create one Q and one V component weight
per specific layer, initialized uniformly on `[0.5, 1.5]`, and penalize the
absolute normalized dot product with every historical component-weight vector.

- [ ] **Step 4: Implement one-step fair KD gradient composition**

`ClLoraStrategy.backward` must compute KD gradients with `torch.autograd.grad`
without stepping the optimizer, weight each general-layer B gradient row by

```python
weights = previous_b.norm(dim=1)
weights = weights.numel() * weights / weights.sum().clamp_min(1e-12)
```

then backpropagate task loss plus specific-weight orthogonality once and add the
weighted KD gradients to the corresponding `.grad`. The engine performs exactly
one optimizer step. Use official `temperature=2`, `kd_weight=5`, and
`specific_orthogonality_weight=1e-4` as defaults subject to the common
validation policy.

- [ ] **Step 5: Run focused and integration tests**

Run: `python -m pytest tests/unit/test_cl_lora.py tests/unit/test_optimizer_steps.py tests/integration/test_adapted_methods_tiny.py -q`

Expected: PASS; CL-LoRA retains its distinct KD-gradient mechanism without
doubling optimizer steps.

- [ ] **Step 6: Commit**

```bash
git add src/sfor_cl/methods/cl_lora.py configs/method/cl_lora.yaml src/sfor_cl/methods/base.py src/sfor_cl/config/schema.py src/sfor_cl/config/validate.py src/sfor_cl/methods/registry.py src/sfor_cl/training/runner.py tests/unit/test_cl_lora.py tests/integration/test_adapted_methods_tiny.py
git commit -m "feat: add CL-LoRA causal LM adaptation"
```

### Task 8: GORP First-Moment Projection

**Files:**
- Create: `src/sfor_cl/methods/gorp.py`
- Create: `src/sfor_cl/training/gorp_adamw.py`
- Create: `configs/method/gorp.yaml`
- Modify: `src/sfor_cl/models/adapters.py`
- Modify: `src/sfor_cl/models/factory.py`
- Modify: `src/sfor_cl/config/schema.py`
- Modify: `src/sfor_cl/config/validate.py`
- Modify: `src/sfor_cl/methods/registry.py`
- Test: `tests/unit/test_gorp.py`
- Modify: `tests/integration/test_adapted_methods_tiny.py`

**Interfaces:**
- Produces: `GorpAdamW.first_moment(parameter) -> Tensor`.
- Produces: `GorpBasis(left, right, rank)` and `GorpStrategy`.
- Extends: `PeftLoraHandle.base_weight`.

- [ ] **Step 1: Write failing optimizer/matrix tests**

```python
def test_gorp_projects_full_and_factor_gradients() -> None:
    left = torch.tensor([[1.], [0.]])
    right = torch.tensor([[1.], [0.]])
    full = torch.ones(2, 2)
    a = torch.ones(1, 2)
    b = torch.ones(2, 1)
    assert torch.equal(project_full(full, left, right), torch.tensor([[0., 1.], [1., 1.]]))
    assert torch.equal(project_a(a, right), torch.tensor([[0., 1.]]))
    assert torch.equal(project_b(b, left), torch.tensor([[0.], [1.]]))
```

Add tests that `first_moment` fails before an Adam update, returns the exact
`exp_avg` afterward, SVD bases use the configured energy rank, and a missing
moment never falls back to plain AdamW.

- [ ] **Step 2: Verify failure**

Run: `python -m pytest tests/unit/test_gorp.py -q`

Expected: FAIL because GORP optimizer/state/projectors are absent.

- [ ] **Step 3: Implement GORP AdamW and basis extraction**

Subclass AdamW only to expose validated first moments. At task consolidation,
SVD each tracked 2-D first-moment matrix `M = U S Vh`, select the smallest rank
meeting the configured energy threshold, and persist `U[:, :r]` and
`Vh[:r].T`. Apply the exact projections:

```python
G_full = G - U @ (U.T @ G @ V) @ V.T
G_A = G_A - (G_A @ V) @ V.T
G_B = G_B - U @ (U.T @ G_B)
```

Check all shapes, finite values, and orthogonality before modifying gradients.

- [ ] **Step 4: Configure GORP model trainability**

For each Q/V PEFT layer, expose and train the base weight plus A/B, while all
other base parameters remain frozen. Use the shared rank, LoRA settings, AdamW
hyperparameters, task step budget, and scheduler. Record full-rank and low-rank
trainable parameter counts separately, plus SVD duration and peak shape.

- [ ] **Step 5: Run focused and tiny integration tests**

Run: `python -m pytest tests/unit/test_gorp.py tests/integration/test_adapted_methods_tiny.py -q`

Expected: PASS with a nonempty first-moment basis after Task 1 and projected
full/A/B gradients on Task 2.

- [ ] **Step 6: Commit**

```bash
git add src/sfor_cl/methods/gorp.py src/sfor_cl/training/gorp_adamw.py configs/method/gorp.yaml src/sfor_cl/models/adapters.py src/sfor_cl/models/factory.py src/sfor_cl/config/schema.py src/sfor_cl/config/validate.py src/sfor_cl/methods/registry.py tests/unit/test_gorp.py tests/integration/test_adapted_methods_tiny.py
git commit -m "feat: add faithful GORP projection"
```

### Task 9: Composable BSR and Three Host Variants

**Files:**
- Create: `src/sfor_cl/methods/bsr.py`
- Modify: `src/sfor_cl/methods/base_svd.py`
- Modify: `src/sfor_cl/methods/sfor.py`
- Modify: `src/sfor_cl/methods/registry.py`
- Create: `configs/method/olora_bsr.yaml`
- Create: `configs/method/sd_lora_bsr.yaml`
- Modify: `configs/method/sfor.yaml`
- Test: `tests/unit/test_bsr.py`
- Modify: `tests/unit/test_wrp.py`
- Modify: `tests/integration/test_adapted_methods_tiny.py`

**Interfaces:**
- Produces: `BsrStrategy(host, mode: Literal["shared", "task_block"])`.
- Requires host properties `block_manager`, `projects_a`, and standard hooks.
- Produces canonical registry mappings for `sfor`, `olora_bsr`, and
  `sd_lora_bsr`.

- [ ] **Step 1: Write failing algebra and composition tests**

```python
def test_wrp_retracts_only_the_blocked_residual() -> None:
    before = torch.tensor([[1., 1.]])
    raw = torch.tensor([[3., 4.]])
    safe = torch.tensor([[1., 0.], [0., 0.]])
    repaired = wrp_tensor(before, raw, safe)
    assert torch.equal(repaired, torch.tensor([[3., 1.]]))


@pytest.mark.parametrize("name", ["olora_bsr", "sd_lora_bsr"])
def test_task_block_bsr_keeps_new_b_trainable(name: str) -> None:
    strategy = create_method(name, MethodConfig(name=name))
    model = make_two_layer_lora_model()
    prepare_second_task(strategy, model)
    assert all(current_b.requires_grad for current_b in current_b_blocks(model))
```

Add tests for wrapper hook order, no double projection for Projected LoRA,
shared-adapter B freeze after Task 1, new task A initialization retraction,
historical bitwise equality, and finite pre/post violation diagnostics.

- [ ] **Step 2: Verify failure**

Run: `python -m pytest tests/unit/test_bsr.py tests/unit/test_wrp.py -q`

Expected: FAIL because no host wrapper or BSR registry variants exist.

- [ ] **Step 3: Implement BSR composition**

Delegate each host hook, then add BSR behavior in the approved order. Shared
mode snapshots B after Task 1 and disables its gradients later. Task-block mode
leaves current B trainable, retracts only current A into the historical safe
projector before runtime construction, and relies on the host to freeze history.
If `host.projects_a` is true, reuse that projection and do not apply it twice.

Implement WRP exactly as:

```python
delta = raw_a.float() - before_a
repaired = before_a + delta @ safe_projector.float()
blocked = torch.eye(safe_projector.shape[0], device=delta.device) - safe_projector
pre = torch.linalg.vector_norm(delta @ blocked)
post = torch.linalg.vector_norm((repaired - before_a) @ blocked)
```

Raise when post violation exceeds `1e-5 * max(1, ||delta||)`.

- [ ] **Step 4: Register canonical method compositions**

Use `BsrStrategy(BaseSvdStrategy(), "shared")` for `sfor`,
`BsrStrategy(OLoraStrategy(...), "task_block")` for `olora_bsr`, and
`BsrStrategy(SdLoraStrategy(...), "task_block")` for `sd_lora_bsr`. Preserve
all host losses, gates, state dictionaries, and diagnostics.

- [ ] **Step 5: Run focused and integration tests**

Run: `python -m pytest tests/unit/test_bsr.py tests/unit/test_wrp.py tests/unit/test_methods.py tests/integration/test_adapted_methods_tiny.py -q`

Expected: PASS; all three hosts meet their distinct closure contracts.

- [ ] **Step 6: Commit**

```bash
git add src/sfor_cl/methods/bsr.py src/sfor_cl/methods/base_svd.py src/sfor_cl/methods/sfor.py src/sfor_cl/methods/registry.py configs/method/sfor.yaml configs/method/olora_bsr.yaml configs/method/sd_lora_bsr.yaml tests/unit/test_bsr.py tests/unit/test_wrp.py tests/integration/test_adapted_methods_tiny.py
git commit -m "feat: compose BSR across LoRA hosts"
```

### Task 10: Provenance, Validation Selection, Protocol Audits, and Main Recipes

**Files:**
- Create: `src/sfor_cl/methods/provenance.py`
- Create: `src/sfor_cl/training/audit.py`
- Create: `src/sfor_cl/runtime/validation_selection.py`
- Modify: `src/sfor_cl/runtime/manifest.py`
- Modify: `src/sfor_cl/runtime/revision_experiments.py`
- Modify: `configs/experiment/revision/main.yaml`
- Create: `configs/experiment/revision/baseline_validation.yaml`
- Create: `configs/experiment/revision/fixed_total_rank.yaml`
- Modify: `src/sfor_cl/config/schema.py`
- Modify: `src/sfor_cl/config/validate.py`
- Modify: `tests/unit/test_revision_protocol.py`
- Modify: `tests/unit/test_slice_runner.py`
- Create: `tests/unit/test_protocol_audit.py`

**Interfaces:**
- Produces: `MethodProvenance(label, repository, commit, adaptation, omissions)`.
- Produces: `TaskAudit` and `ProtocolAudit` with `to_dict()`.
- Produces: `RunStore.update_manifest(payload)` using atomic merge.
- Produces: `ValidationBudget(split_seed=42, holdout_fraction=0.1, candidates=4)`.
- Produces: `select_validation_candidate(records) -> SelectionRecord`.

- [ ] **Step 1: Write failing recipe/provenance tests**

```python
EXPECTED_MAIN = (
    "seq_lora", "replay_5pct", "lwf", "ewc", "projected_lora", "olora",
    "n_lora", "sd_lora", "inflora", "cl_lora", "gorp", "sfor",
    "olora_bsr", "sd_lora_bsr",
)

def test_first_main_slice_contains_exactly_fourteen_approved_methods() -> None:
    cells = select_cells("main", model="qwen3_4b_base",
                         benchmark="standard_cl_4", order="order_1", seed=42)
    assert tuple(cell.method for cell in cells) == EXPECTED_MAIN
```

Add tests that every main method has immutable provenance, adapted methods are
labeled, CL-LoRA lists its three explicit omissions, and task audits reject
step/LR/replay/Fisher mismatches. Add validation-selection tests using:

```python
def test_selection_rejects_test_metrics_and_mismatched_budgets() -> None:
    with pytest.raises(ValueError, match="validation"):
        select_validation_candidate([CandidateResult("a", "test", "split", 0.9)])
    records = [
        CandidateResult(str(i), "validation", "split", float(i))
        for i in range(3)
    ]
    with pytest.raises(ValueError, match="four candidates"):
        select_validation_candidate(records)
```

Add a fixed-total-rank recipe test asserting that O-LoRA, N-LoRA, SD-LoRA,
InfLoRA, O-LoRA+BSR, and SD-LoRA+BSR use rank 2 per block on the four-task
benchmark, so their final cumulative block rank is 8. Shared-adapter controls
remain rank 8.

- [ ] **Step 2: Verify the old 10-cell grid fails**

Run: `python -m pytest tests/unit/test_revision_protocol.py tests/unit/test_slice_runner.py tests/unit/test_protocol_audit.py -q`

Expected: FAIL because the grid still has 10 methods, manifests lack audit
fields, and validation/fixed-rank recipes do not exist.

- [ ] **Step 3: Implement provenance and audit records**

Create a constant mapping for every main method. `ProtocolAudit.finish_task`
must validate planned versus executed steps, initial LR against configured LR,
finite final LR/loss components, replacement count for Replay-5%, exact Fisher
sample count for EWC, trainable/stored parameter counts, auxiliary forward and
SVD counters, history equality, and WRP tolerances.

`RunStore.update_manifest` reads the current JSON, rejects changes to
`config_hash`, deep-merges the supplied protocol section, and writes through
`atomic_json`.

- [ ] **Step 4: Implement validation-only selection and leakage guards**

Create a deterministic 10% holdout from each prepared training task using split
seed 42. The selector accepts exactly four candidate results for every method
that has a tunable method-specific hyperparameter, requires one validation
split hash across candidates, sorts by the approved validation sequence score,
uses candidate ID as a deterministic tie break, and writes the selected config
hash and candidate scores. It rejects records labeled `test`, any test-artifact
path, mixed split hashes, duplicate candidates, and more or fewer than four
candidates. Methods whose official configuration has no tuned method-specific
value record `selection_mode="fixed_official"` and do not inspect metrics.

Encode these exact four-candidate validation grids:

```python
VALIDATION_GRIDS = {
    "ewc": ({"ewc_lambda": 10.0}, {"ewc_lambda": 100.0},
            {"ewc_lambda": 1000.0}, {"ewc_lambda": 10000.0}),
    "lwf": ({"lwf_weight": 0.25}, {"lwf_weight": 0.5},
            {"lwf_weight": 1.0}, {"lwf_weight": 2.0}),
    "olora": ({"orthogonality_weight": 0.1}, {"orthogonality_weight": 0.25},
              {"orthogonality_weight": 0.5}, {"orthogonality_weight": 1.0}),
    "n_lora": ({"n_lora_l1_weight": 1e-6}, {"n_lora_l1_weight": 1e-5},
               {"n_lora_l1_weight": 1e-4}, {"n_lora_l1_weight": 1e-3}),
    "inflora": ({"inflora_lambda_start": 0.95, "inflora_lambda_end": 0.97},
                {"inflora_lambda_start": 0.97, "inflora_lambda_end": 0.98},
                {"inflora_lambda_start": 0.97, "inflora_lambda_end": 0.99},
                {"inflora_lambda_start": 0.98, "inflora_lambda_end": 0.99}),
    "cl_lora": ({"cl_kd_weight": 1.0}, {"cl_kd_weight": 2.5},
                {"cl_kd_weight": 5.0}, {"cl_kd_weight": 10.0}),
    "gorp": ({"gorp_energy": 0.90}, {"gorp_energy": 0.93},
             {"gorp_energy": 0.95}, {"gorp_energy": 0.97}),
    "sfor": ({"tau": 0.90}, {"tau": 0.93}, {"tau": 0.95}, {"tau": 0.97}),
    "olora_bsr": ({"tau": 0.90}, {"tau": 0.93},
                  {"tau": 0.95}, {"tau": 0.97}),
    "sd_lora_bsr": ({"tau": 0.90}, {"tau": 0.93},
                    {"tau": 0.95}, {"tau": 0.97}),
}
```

SeqLoRA, Replay-5%, Projected LoRA, and SD-LoRA use fixed protocol/official
values and record `fixed_official`. Each selected result is frozen by config
hash before any main-table test run.

- [ ] **Step 5: Replace the main recipe and add capacity-matched sensitivity**

Set `MAIN_METHODS = EXPECTED_MAIN`. Keep models, orders, seeds, rank, epoch, and
variant unchanged. Move `inc_lora` and `mature_sfor` to capacity/ablation
recipes and expose `replay_500` only in an extra-budget recipe. Ensure main
configs disable mechanism probes. Add `fixed_total_rank` with rank 2 task blocks
for the six task-wise methods listed in the test and rank 8 shared controls.
Add `baseline_validation` cells that use only deterministic train holdouts and
carry a `validation_only` variant that cannot invoke test evaluation.

- [ ] **Step 6: Run recipe, selection, and audit tests**

Run: `python -m pytest tests/unit/test_revision_protocol.py tests/unit/test_slice_runner.py tests/unit/test_protocol_audit.py -q`

Expected: PASS; the selected first main group is exactly 14 cells in approved
order, every cell composes, validation selection cannot consume test records,
and final cumulative rank is matched in the sensitivity recipe.

- [ ] **Step 7: Commit**

```bash
git add src/sfor_cl/methods/provenance.py src/sfor_cl/training/audit.py src/sfor_cl/runtime/validation_selection.py src/sfor_cl/runtime/manifest.py src/sfor_cl/runtime/revision_experiments.py configs/experiment/revision/main.yaml configs/experiment/revision/baseline_validation.yaml configs/experiment/revision/fixed_total_rank.yaml src/sfor_cl/config/schema.py src/sfor_cl/config/validate.py tests/unit/test_revision_protocol.py tests/unit/test_slice_runner.py tests/unit/test_protocol_audit.py
git commit -m "feat: audit fourteen-method main protocol"
```

### Task 11: Deterministic Stage Resume and Tiny End-to-End Sequences

**Files:**
- Modify: `src/sfor_cl/runtime/manifest.py`
- Modify: `src/sfor_cl/training/checkpoint.py`
- Modify: `src/sfor_cl/training/runner.py`
- Modify: `src/sfor_cl/training/engine.py`
- Modify: `tests/integration/test_tiny_sequence.py`
- Create: `tests/integration/test_method_resume.py`

**Interfaces:**
- Produces: `RunStore.completed_stages() -> tuple[StageRecord, ...]`.
- Produces: `load_latest_stage(model, strategy, store) -> ResumeState`.
- Extends: `ContinualEngine.run(start_task_index=0)`.

- [ ] **Step 1: Write failing interrupted/resumed equivalence tests**

Create a deterministic two-task tiny model run. Execute once uninterrupted.
Execute a second copy through Task 1, reconstruct model/strategy/runtime from
disk, and execute Task 2. Assert exact equality for final trainable tensors,
task-block spans, replay RNG/memory, method state, task score matrix, and
protocol audit records.

Also create one resume case each for EWC, InfLoRA, CL-LoRA, GORP, and
SD-LoRA+BSR using tiny tensors rather than external model assets.

- [ ] **Step 2: Verify current resume behavior fails**

Run: `python -m pytest tests/integration/test_tiny_sequence.py tests/integration/test_method_resume.py -q`

Expected: FAIL because existing runs only validate config hashes and cannot load
dynamic method state or skip completed stages.

- [ ] **Step 3: Implement complete stage discovery and restoration**

`completed_stages` must accept only contiguous final stage directories with
valid `stage.json` and `training_state.pt`; a `.tmp` stage is ignored and a gap
raises. Restore model adapter tensors before method state, then RNG states,
strategy state, score matrix, and next task index. Recreate the next task's
optimizer/scheduler only after `strategy.before_task` prepares its parameters.

Do not reuse the previous task optimizer on a normal continuation. When
resuming inside a partially completed task is unsupported, fail explicitly;
stage-boundary resume is the required contract.

- [ ] **Step 4: Run resume and engine tests**

Run: `python -m pytest tests/integration/test_tiny_sequence.py tests/integration/test_method_resume.py tests/unit/test_optimizer_steps.py -q`

Expected: PASS with uninterrupted and stage-resumed final states equal.

- [ ] **Step 5: Commit**

```bash
git add src/sfor_cl/runtime/manifest.py src/sfor_cl/training/checkpoint.py src/sfor_cl/training/runner.py src/sfor_cl/training/engine.py tests/integration/test_tiny_sequence.py tests/integration/test_method_resume.py
git commit -m "feat: resume audited continual stages"
```

### Task 12: Reporting, Documentation, and Final Pre-Experiment Verification

**Files:**
- Modify: `src/sfor_cl/reporting/load.py`
- Modify: `src/sfor_cl/reporting/tables.py`
- Modify: `src/sfor_cl/reporting/revision.py`
- Modify: `docs/methods.md`
- Modify: `docs/baseline_lineage.md`
- Modify: `docs/standard_protocol.md`
- Modify: `docs/revision_experiments.md`
- Modify: `tests/unit/test_reporting.py`
- Modify: `tests/unit/test_revision_reporting.py`
- Modify: `tests/smoke/test_documentation.py`

**Interfaces:**
- Consumes: provenance, adaptation, parameter-budget, and auxiliary-compute
  manifest fields.
- Produces: main-table labels and footnotes that distinguish exact
  reproductions, causal-LM adaptations, BSR hosts, and resource budgets.

- [ ] **Step 1: Write failing reporting/documentation tests**

Add a fixture containing all 14 methods and assert table order, labels,
adaptation markers, GORP full-rank parameter disclosure, Replay-5% replacement
budget, and SD/Inf/CL source commits. Assert Projected LoRA never renders as
Adaptive SVD and IncLoRA never renders as InfLoRA.

- [ ] **Step 2: Verify failure**

Run: `python -m pytest tests/unit/test_reporting.py tests/unit/test_revision_reporting.py tests/smoke/test_documentation.py -q`

Expected: FAIL because current tables and documentation describe the old
10-method protocol.

- [ ] **Step 3: Update reporting and method documentation**

Render the approved main-table order. Add footnotes for causal-LM adaptations,
CL-LoRA omissions, current/stored parameters, auxiliary compute, and GORP's
full-rank Q/V updates. Describe the corrected per-task optimizer/scheduler,
fixed replay budget, EWC convention, official O-LoRA formula, and BSR host
contracts. Preserve bilingual documentation where the existing document is
bilingual.

- [ ] **Step 4: Run the complete local verification suite**

Run:

```bash
python -m pytest -q
python scripts/run_revision_slice.py --recipe main --model qwen3_4b_base --benchmark standard_cl_4 --order order_1 --seed 42
git diff --check
```

Expected: all tests pass; dry-run reports `selected_cells=14` in approved order,
with rank 8, one epoch, `main_outcomes`, Qwen3-4B, `standard_cl_4`, `order_1`,
seed 42; `git diff --check` emits no errors.

- [ ] **Step 5: Perform final source and invariant audit**

For each official method, compare implemented equations, initialization,
trainability, lifecycle, defaults, and target modules with the pinned source.
Record the comparison in `docs/baseline_lineage.md`. Confirm no method silently
falls back, no main cell enables mechanism probes, and the existing user edit in
`tests/smoke/test_cli.py` is preserved.

- [ ] **Step 6: Commit**

```bash
git add src/sfor_cl/reporting/load.py src/sfor_cl/reporting/tables.py src/sfor_cl/reporting/revision.py docs/methods.md docs/baseline_lineage.md docs/standard_protocol.md docs/revision_experiments.md tests/unit/test_reporting.py tests/unit/test_revision_reporting.py tests/smoke/test_documentation.py
git commit -m "docs: finalize faithful main-table protocol"
```

## Completion Criteria

- The complete local pytest suite passes from a clean process.
- The first main slice dry-run contains exactly the approved 14 cells.
- Every task begins with a fresh optimizer and scheduler at the configured LR.
- All main rows have equal optimizer-step budgets; Replay-5% has exactly 5%
  replacements and no extra steps.
- Formula and invariant tests cover every corrected or adapted method.
- Stage-boundary resume is deterministic for dynamic method state.
- Manifests contain provenance, adaptation, parameter, compute, loss, and
  invariant audits.
- No A100 command or remote mutation occurs during implementation or local
  verification.
