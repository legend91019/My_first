# BOD-Aware BSR Extension Design

Date: 2026-08-16

## Objective

Add two BOD-aware methods as a separately versioned extension cohort:

1. `bod_projected_lora`, reported as **Projected LoRA+BSR**;
2. `bod_olora`, reported as **O-LoRA+BSR**.

The extension tests whether controlling effective LoRA-update drift in historical
input subspaces repairs Bilinear Orthogonality Deviation (BOD). It does not
replace SFOR, and it does not add an SD-LoRA+BSR method.

The implementation and experiment gates must test correctness and mechanism
behavior. They must not require either method to beat its host baseline or reach
SOTA, and no hyperparameter may be changed to obtain a favorable ranking.

## Identity And Result Isolation

Existing method IDs, configurations, runs, and results named `olora_bsr` or
`sd_lora_bsr` are immutable historical assets. They use an earlier BSR contract
and must not be overwritten, renamed, or silently interpreted as the methods in
this design.

The new internal IDs are exactly `bod_projected_lora` and `bod_olora`. Their
paper-facing labels are `Projected LoRA+BSR` and `O-LoRA+BSR`. New validation,
gate, and main-extension runs use a new `bod_bsr_v1` namespace.

The original main cohort was produced from a frozen deployment. The new methods
therefore form an extension cohort with a new deployment identity. Aggregation
may compare cohorts only when protocol hash, official asset hash, model,
training axes, prompt, decoding, and evaluation settings match. It must retain
both deployment identities rather than pretending they came from one commit.

## Shared Standard CL Protocol

Both methods inherit the frozen faithful Standard CL protocol without changes:

- official O-LoRA `CL_Benchmark` assets and semantic labels;
- official literal prompt serialization;
- free greedy generation with illegal outputs counted as errors and reported;
- the complete 7,600-example test set for each task;
- Qwen3-4B Base and Qwen3-8B Base;
- rank 8, alpha 32, dropout 0.1, and `q_proj`/`v_proj` targets;
- one epoch, micro-batch 1, gradient accumulation 8, AdamW, learning rate
  `1e-4`, weight decay 0, constant scheduler, and zero warmup;
- orders 1/2/3 and seeds 42/2026/38.

No test reference, test metric, or main-result cell may select a method
hyperparameter.

## Host Method Contracts

### Projected LoRA+BSR

Projected LoRA+BSR retains one shared adapter. Task 1 trains both A and B. On
later tasks, both A and B remain trainable. It retains the same historical
feature collection and A-gradient projection used by Projected LoRA, adds the
same WRP closure used by SFOR, and adds the effective-update regularizer defined
below.

It differs from SFOR only in the intended method mechanism: SFOR freezes B after
Task 1 and has no effective-update drift loss; Projected LoRA+BSR leaves B
trainable and uses the drift loss. It must not inherit SFOR's B-freezing
invariant.

### O-LoRA+BSR

O-LoRA+BSR retains O-LoRA's task-block rank growth, historical A/B freezing,
current-block trainability, and official soft A-orthogonality loss. At each task
after Task 1, WRP and the effective-update regularizer operate only on the new
current block. Historical blocks remain bitwise unchanged. Inference activates
the cumulative O-LoRA blocks exactly as in the host method.

## One Shared WRP Contract

SFOR, Projected LoRA+BSR, and O-LoRA+BSR use the same implementation of WRP.
For the narrow historical feature core `U_k`, define

```text
P_safe = I - U_k U_k^T

A_after = A_before + (A_raw - A_before) P_safe
```

The three methods share feature sampling, mask handling, SVD, `tau`, `k_min`,
`max_k`, projector construction, `wrp_tensor()`, numerical validation, and
post-WRP audit tolerance. No copy or method-specific approximation of WRP is
allowed.

For Projected LoRA+BSR, `A_before` is the shared A immediately before the real
optimizer step. For O-LoRA+BSR, it is the current task block's A immediately
before that step. WRP runs after the host post-step hook and modifies no B
tensor.

## Dual Historical Subspaces

Each layer uses one SVD of the same bounded, mask-aware historical feature
matrix. That SVD produces two nested right/input-side cores:

- `U_k`: the existing adaptive narrow core, whose rank is selected by the
  frozen `tau`, `k_min`, and `max_k=20` rule. It defines A-gradient projection
  and WRP.
- `U_K`: the first `K=min(64, r_available)` right singular vectors from the
  same SVD. It defines the effective-update regularizer. The fixed cap 64 is a
  method constant and is not tuned.

The implementation must enforce `span(U_k) subseteq span(U_K)`. If fewer than
64 singular vectors are available, all available vectors are used. A layer for
which `K=k` remains valid but must report that its soft-only band has zero
width. Projector numerics for `U_k` must remain identical to the existing SFOR
and Projected LoRA implementation.

The feature collector exposes a structured per-layer result containing the
narrow core, wide core, safe projector, singular values, narrow rank, and wide
rank. Existing callers that request only projectors continue to receive the
same tensors.

## Effective-Update BSR Loss

Raw A or B norms are not regularized because LoRA has gauge symmetry:

```text
BA = (cB)(A/c).
```

At the beginning of every task after Task 1, after host block creation and any
initial WRP retraction, snapshot the trainable target's `A0`, `B0`, and LoRA
scaling `s`. For layer `l`, define

```text
D_l = s_l * (B_l A_l - B0_l A0_l) U_K,l

L_BSR = lambda_eff * mean_l(mean(D_l^2)).
```

The implementation evaluates this as

```text
B_l @ (A_l @ U_K,l) - B0_l @ (A0_l @ U_K,l)
```

and must never materialize the full `B_l @ A_l` matrix. The task-1 BSR loss is
exactly zero. The loss is also exactly zero at every later task anchor before
training. It is invariant, up to floating-point tolerance, under reciprocal
LoRA factor rescaling when both current and anchor factors are transformed
consistently.

For Projected LoRA+BSR, the target and anchor are the complete shared A/B
tensors. For O-LoRA+BSR, they are only the current task block slices. The loss
must propagate finite gradients to both current A and current B whenever the
drift is nonzero.

Only `lambda_eff` is selected. The wide rank cap, WRP parameters, optimizer,
rank, data, and all shared protocol fields remain frozen.

## Lifecycle And Composition Order

For each task, the strategy executes in this order:

1. run the host `before_task` hook;
2. attach the historical feature collector as required;
3. on later tasks, apply initial WRP to a newly created O-LoRA A block;
4. snapshot current-task A/B/scaling anchors;
5. construct the task-local optimizer over the declared trainable parameters;
6. compute causal-LM loss, host loss terms, and effective-update BSR loss;
7. backpropagate once through the combined loss;
8. run host gradient processing, then the shared narrow-core A projection;
9. capture pre-step A and execute the real optimizer step;
10. run host post-step behavior, then the shared WRP closure;
11. validate finite values, WRP tolerance, and frozen history;
12. after the task, update both cores from one feature SVD and checkpoint all
    state required for deterministic resume.

Projected LoRA's existing A projection must execute exactly once. Wrapping it
must not double-project its gradient.

## State, Audit, And Resource Accounting

Checkpoints store and restore:

- host strategy state;
- method mode and `lambda_eff`;
- narrow/wide subspace configuration;
- per-layer task anchors A0/B0/scaling;
- latest WRP violations;
- feature samples sufficient to reproduce both cores;
- current O-LoRA block spans and historical snapshots.

Resume must reproduce an uninterrupted tiny sequence exactly within the
repository's existing deterministic tolerance. Missing, incompatible, or
non-finite anchors/cores are hard errors; there is no silent fallback to zero
regularization.

Each stage records BSR loss, unweighted effective drift, narrow/wide ranks,
soft-only band width, WRP pre/post violations, projection energy, A/B/BA norms,
effective old-subspace drift, old-logit KL, active trainable parameters,
optimizer-state bytes, stored adapter parameters, auxiliary forwards, SVD
count/time/peak matrix size, GPU peak memory, and wall/GPU time.

## Validation And Experiment Gates

Both methods use the same official-v3 training holdout and the same four-value
candidate budget for `lambda_eff`. The four values must be declared before any
candidate is run, written into a new validation contract, and selected by the
same validation-only metric. Width, WRP, and host-specific coefficients are not
searched. The resulting selection lock binds the complete candidate evidence,
protocol, asset, model/order/seed axes, shared trainer signature, and deployment
identity.

After local and remote tests pass, run these full free-generation gates in
order:

1. `bod_projected_lora`: Qwen3-4B, Order-1, seed 42;
2. `bod_olora`: Qwen3-4B, Order-1, seed 42.

Each gate contains the complete 76,000 staged predictions. It passes when
scores and losses are finite, illegal outputs are fully counted as errors,
predictions use no reference leakage, WRP closes within tolerance, historical
O-LoRA blocks remain frozen, A/B receive the intended gradients, checkpoints
resume, and resource/audit fields are complete. Relative accuracy is reported
but is not a pass condition.

For mechanism attribution, Projected LoRA uses three fixed variants on the same
gate axis: host Projected LoRA, Projected LoRA+WRP, and Projected LoRA+WRP+
effective-update BSR. This is an ablation, not an extra main-table method.

Only after both gates pass may the extension launch
`2 methods x 2 models x 3 orders x 3 seeds = 36 cells`. The full 36-cell launch
requires explicit user confirmation. Fresh `olora` and `projected_lora` anchor
cells from the new deployment verify that unrelated host behavior did not
change before cross-deployment comparison.

## Test Contract

Implementation follows red-green-refactor testing. Required tests cover:

- the existing SFOR projector and `wrp_tensor()` numerics remaining unchanged;
- narrow/wide cores being nested and derived from one SVD;
- zero BSR penalty on Task 1 and at a later-task anchor;
- positive penalty for old-subspace effective-update drift;
- reciprocal A/B rescaling invariance;
- finite nonzero gradients reaching current A and B;
- no construction of a full output-by-input `BA` tensor;
- shared-adapter B remaining trainable for `bod_projected_lora`;
- current-block-only anchors/WRP and bitwise frozen history for `bod_olora`;
- projection executing once and WRP matching SFOR exactly;
- state round-trip and interrupted/resumed tiny-sequence equivalence;
- configuration, provenance, selection-lock, namespace, and reporting identity;
- complete finite loss, gradient, audit, and resource records.

The complete pytest suite, configuration dry runs, and remote GPU smoke tests
must pass before any full gate starts.

## Explicit Non-Goals

- Do not implement or run a new SD-LoRA+BSR method.
- Do not overwrite historical `olora_bsr` or `sd_lora_bsr` assets.
- Do not replace SFOR or change its method definition.
- Do not tune rank, wide-core width, WRP, training data, epochs, batch size,
  optimizer, learning rate, prompt, decoding, or evaluation.
- Do not use test results to choose `lambda_eff`.
- Do not claim SOTA or faithful reproduction from a single gate cell.
- Do not start the 36-cell extension or any larger grid without explicit user
  confirmation.
