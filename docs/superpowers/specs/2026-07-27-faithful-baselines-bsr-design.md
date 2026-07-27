# Faithful Continual-LoRA Baselines and BSR Design

Date: 2026-07-27

## Objective

Repair the shared continual-learning protocol, replace ambiguous or inaccurate
baseline implementations with auditable reproductions, add the required recent
baselines to the numerical main table, and evaluate Bilinear-Safe Repair (BSR)
as a host-independent protection layer.

This work is local-only. It must not connect to, stop, or alter experiments on
the A100 server.

## Scope

The numerical main table contains exactly these 14 method rows:

1. `seq_lora` (SeqLoRA)
2. `replay_5pct` (Replay-5%)
3. `lwf` (LwF)
4. `ewc` (EWC)
5. `projected_lora` (Projected LoRA / historical Base-SVD LoRA)
6. `olora` (O-LoRA)
7. `n_lora` (N-LoRA)
8. `sd_lora` (SD-LoRA, causal-LM adaptation)
9. `inflora` (InfLoRA, causal-LM adaptation)
10. `cl_lora` (CL-LoRA, causal-LM adaptation)
11. `gorp` (GORP)
12. `sfor` (SFOR = Projected LoRA + BSR)
13. `olora_bsr` (O-LoRA + BSR)
14. `sd_lora_bsr` (SD-LoRA + BSR)

`inc_lora` moves to a capacity-control table because it is not InfLoRA.
`mature_sfor` moves to an extension/ablation table because bounded rank growth
changes the parameter budget. `replay_500` is an extra-resource appendix row.

The table must call `projected_lora` Base-SVD LoRA or Projected LoRA. It must not
identify it as the full-parameter Adaptive SVD method from Sculpting Subspaces.

## Source Provenance

Implementations and adaptations are audited against these fixed official
repository revisions:

- InfLoRA: `liangyanshuo/InfLoRA` at
  `e08b00edd54f2f10cf2f9826eae7d44fdcb6354b`
- SD-LoRA: `WuYichen-97/SD-Lora-CL` at
  `8bacded6eb44786db071f66fb90a87dd660d94ea`
- CL-LoRA: `JiangpengHe/CL-LoRA` at
  `df4e74efe589ca1aa872d3843315ab6851192cf3`
- N-LoRA: `PKU-YuanGroup/N-LoRA` at
  `7301afe5f0e3ef68461fda4b0d103dd83b2b6277`
- GORP: `Wcxwcxw/GORP` at
  `d4dbcdde8df6faea54c39823379a3003296fec7f`

O-LoRA is checked against the existing local official snapshot. Every run
manifest records the source URL, source commit, method-contract version, and
whether the row is an adaptation.

## Fairness Contract

All main-table rows use the same model asset, prepared data, task order, split,
seed mapping, sample ordering, target modules, per-active-adapter rank, LoRA
alpha and dropout, maximum sequence length, precision, micro-batch size,
gradient accumulation, epoch count, gradient clipping, evaluation procedure,
and checkpoint policy.

Every task starts with a newly constructed optimizer and scheduler. All normal
methods use the same AdamW factory, learning rate, betas, epsilon, weight decay,
warmup, and decay rule. Each task starts at the same learning rate and receives
the same optimizer-step budget. Optimizer momentum and scheduler progress never
cross task boundaries.

GORP is the only optimizer exception because its method definition modifies
Adam first moments and gradient projection. It uses the shared AdamW
hyperparameters and task-local scheduler, with only the published GORP
projection behavior added.

Method-specific coefficients, temperatures, thresholds, and memory ratios use
an equal validation-only tuning budget: the same validation split, number of
candidates, and selection metric. Selected values are frozen before testing and
shared across test orders, seeds, and model sizes. Test metrics never select
hyperparameters.

Replay-5% preserves the common sample-position and optimizer-step budget. Five
percent of positions are deterministically replaced with reservoir samples;
they are not appended to the current-task data. Auxiliary method computation,
including teacher forwards, Fisher estimation, covariance collection, and SVD,
does not add optimizer steps and is reported separately.

Task-wise methods retain rank 8 for each active task block as part of their
method contract. The main table reports both current trainable parameters and
cumulative stored adapter parameters. A separate fixed-total-rank sensitivity
analysis checks whether capacity growth explains the result.

## Method Contracts

### Common anchors

- SeqLoRA continuously updates one unprotected LoRA adapter.
- Replay-5% uses deterministic fixed-budget replacement from a reservoir.
- LwF snapshots the teacher at each task boundary, evaluates it without
  gradients, and applies token-level KL with the published `T^2` scaling.
  Cross-entropy, raw KL, weighted KL, and their ratio are logged.
- EWC accumulates constraints from all historical tasks. Fisher is counted by
  examples, not batches; the exact sample budget is logged; and the quadratic
  penalty uses the `lambda / 2` convention.

### Existing LoRA baselines

- Projected LoRA collects historical layer-input features, projects only A
  gradients into the historical null space, and leaves B trainable.
- O-LoRA creates one block per task, freezes historical blocks, and uses the
  official `sum(abs(A_old @ A_new.T))` soft orthogonality penalty.
- N-LoRA creates one block per task, freezes historical blocks, and applies L1
  regularization to the current effective low-rank update. Initialization,
  matrix orientation, targets, coefficient, and lifecycle are checked against
  the fixed official LLM source.

### SD-LoRA causal-LM adaptation

SD-LoRA preserves the official scalable decoupled mechanism: one task block,
frozen historical blocks, normalized low-rank update directions, and learned
magnitude gates for historical and current components. Qwen `q_proj` and
`v_proj` replace ViT Q/V projections. The common causal-LM loss and training
protocol replace the visual classifier. The row is always labeled adapted.

### InfLoRA causal-LM adaptation

InfLoRA preserves task-wise cumulative blocks, frozen history, DualGPM, the
published threshold schedule, feature-subspace retain/remove switching, and
subspace-derived initialization of the new A. The initialized A remains fixed
and the current B is trained, matching the official implementation.

Attention-mask-aware token inputs to each target projection replace image patch
features. Their second-order statistics replace the ViT activation covariance.
There is no visual classifier pool or task-identity classifier. The row is
always labeled adapted.

### CL-LoRA causal-LM adaptation

CL-LoRA maps the official general/specific depth split to Qwen: the first half
of transformer layers uses task-shared Q/V adapters, and the second half uses
task-specific Q/V adapters. It retains frozen historical task-specific
adapters, trainable component weights, orthogonality between task-specific
component weights, teacher distillation, and the official row-wise A-gradient
importance weighting derived from the previous shared adapter.

Token-level LM KL over non-masked target positions replaces visual
classification KD. The class-prototype head, concatenated visual feature
classifier, and classifier-weight similarity reconstruction have no causal-LM
equivalent and are explicitly omitted rather than imitated with an unrelated
mechanism. The row is always labeled adapted, and the omissions are documented
in reports.

### GORP

GORP preserves the official use of Adam first-moment matrices, SVD-based basis
updates, and joint projection of selected full-rank and LoRA gradients. Its
target-module selection and matrix orientations are checked against the fixed
official causal-LM source. SVD time, frequency, rank, and peak matrix size are
reported.

## BSR Contract

BSR consists of factor-side closure, historical-feature A-side routing, and
post-optimizer residual retraction (WRP). It is a wrapper around a host method,
not a replacement for the host loss or lifecycle.

For a shared adapter, as in Projected LoRA, B is learned on Task 1 and frozen
afterward. A gradients are routed into the safe right-side subspace, and every
real optimizer update is retracted into the same subspace. This row is the
canonical SFOR method.

For task-wise hosts, historical A/B blocks are frozen. A new block is first
retracted into the historical feature-safe subspace, then its A gradients and
post-step residuals are constrained there. The new B remains trainable. This is
bilinearly safe because multiplication by B cannot move `B_new @ A_new` outside
the right/input subspace occupied by A. It also avoids freezing a zero-
initialized B and making the new block ineffective.

O-LoRA + BSR retains O-LoRA's official soft A-to-A penalty. SD-LoRA + BSR
retains normalized directions and magnitude gates. BSR does not silently remove
or replace host-specific behavior.

Composition order per optimizer update is:

1. compute the host loss and host regularizers;
2. backpropagate;
3. run host gradient processing;
4. route A gradients through the safe projector;
5. capture the pre-step A state;
6. execute the real optimizer step;
7. run host post-step behavior;
8. retract the A residual with WRP;
9. check host and BSR invariants.

## Architecture

The runner owns data, randomness, budgets, task-local optimizer/scheduler
construction, evaluation, checkpoints, and manifests. A strategy may modify
trainability, loss, gradients, post-step parameters, or task-transition state
only through declared lifecycle hooks.

The task lifecycle is:

1. restore sequence and method state if resuming;
2. let the method prepare the task, including block creation and pre-statistics;
3. construct a fresh optimizer over the resulting trainable parameters;
4. construct a fresh scheduler for that task's exact step count;
5. train and collect declared diagnostics;
6. consolidate method state at the task boundary;
7. evaluate all seen tasks;
8. write the stage checkpoint and audited manifest fields.

Task-block adapter handles explicitly record block slices, active block,
cumulative rank, and frozen history. Standard cumulative methods may use the
identity `B_cat @ A_cat = sum(B_t @ A_t)`. SD-LoRA uses a dedicated forward path
because each direction has its own normalization and magnitude gate.

A shared feature-routing service provides mask-aware streaming statistics,
bounded SVD, projectors, DualGPM primitives, and numerical diagnostics.
Individual strategies select only the operations specified by their papers.

The BSR wrapper delegates host hooks and adds routing, retraction, and invariant
checks in the documented order. Projected LoRA shares its existing routing
service with the wrapper so its gradient is not projected twice.

GORP receives a dedicated optimizer adapter. No other method may replace the
shared optimizer factory.

## Checkpoints and Manifests

Every stage checkpoint stores the task index, exact optimizer step, task-local
optimizer/scheduler state, task-block boundaries, trainability state, method
state, replay reservoir, teacher snapshot metadata, Fisher state, DualGPM and
projectors, SD-LoRA gates, CL-LoRA general/specific state, GORP moments, and RNG
state required for deterministic resume.

Every manifest records per-task initial/final learning rates, scheduler reset,
sample positions, replay replacements, optimizer steps, trainable parameters,
stored adapter parameters, auxiliary forwards, Fisher examples, SVD counts and
peak shapes, loss components, historical-parameter equality checks, projector
error, WRP pre/post violations, non-finite checks, source provenance, adaptation
label, and method-contract version.

## Failure Policy

The run fails rather than silently falling back when any of these occurs:

- a historical parameter changes;
- a projector has invalid dimensions or orthogonality;
- masked statistics include padding or contain no valid tokens;
- a loss, gradient, Fisher value, SVD result, or gate is non-finite;
- a checkpoint task block or rank does not match the configured method;
- InfLoRA or CL-LoRA lacks a required adapted mechanism;
- GORP cannot access the required Adam first moment;
- BSR cannot identify the host's A/B block boundaries;
- replay, Fisher, scheduler, or parameter budgets disagree with the manifest.

No failure may trigger an automatic change to rank, batch size, epochs, data
size, learning rate, method definition, or target modules.

## Verification Strategy

Implementation follows test-driven development.

Formula-level tests compare deterministic small tensors with each published or
official-code equation: O-LoRA L1 orthogonality, N-LoRA effective-update L1,
EWC `lambda / 2`, DualGPM updates and retain/remove switching, SD-LoRA
direction/magnitude composition, CL-LoRA gradient weighting, and GORP moment
projection.

Invariant tests verify frozen-history bitwise equality, InfLoRA fixed A and
trainable B, trainable new B for O-LoRA/SD-LoRA + BSR, cumulative block
equivalence, projector properties, and near-zero post-WRP blocked residual.

Protocol tests verify identical task-local learning-rate traces, empty optimizer
state at each task start, equal optimizer-step counts, fixed-budget replay, and
exact example-count Fisher estimation.

Tiny causal-LM integration tests cover at least two tasks, evaluation,
checkpoint/resume equivalence, strategy-state isolation, and each new method's
critical lifecycle. Recipe tests require exactly the approved 14 main-table
methods and complete provenance/budget fields.

Local acceptance requires the complete pytest suite, configuration validation,
14-cell dry-run, tiny-sequence tests, resume tests, and a final independent code
review. GPU-scale experiments are explicitly outside this local implementation
phase.
