# Standard CL Mechanism Tracking and Projected/SFOR Ablation Design

## Scope

This experiment package explains how factor-level constraints affect effective
LoRA weight drift and old-task behavior. It uses Qwen3-8B Base and the faithful
Official CL Benchmark v3 protocol. Projected LoRA+BSR is excluded from every new
recipe, report, figure, caption, and paper-facing table. Existing raw runs remain
archival and are never treated as paper evidence.

## Shared Protocol

- Model: Qwen3-8B Base.
- Order: Order-1 (`DBpedia -> Amazon -> Yahoo -> AG News`).
- Seeds: 42, 2026, and 38.
- Rank 8, alpha 32, dropout 0.1, q/v targets, one epoch, micro batch 1,
  gradient accumulation 8, learning rate 1e-4, weight decay 0, constant
  scheduler, warmup 0, and maximum input length 512.
- Literal O-LoRA prompt, free greedy generation, semantic labels, and official
  exact match remain unchanged.
- New namespaces cannot reuse or overwrite main, BSR-extension, or older
  mechanism artifacts.

## Mechanism Cohort

The mechanism cohort trains only DBpedia and Amazon. It contains five methods:

1. Projected LoRA.
2. SFOR.
3. O-LoRA.
4. O-LoRA+WRP diagnostic, implemented as task-block O-LoRA with historical
   A-gradient projection and post-optimizer WRP, without effective-update BSR.
5. O-LoRA+BSR, the selected effective-update BSR implementation.

The cohort contains 15 cells. The O-LoRA+WRP row is diagnostic-only and does not
enter the Standard CL main table.

## Probe Contract

A deterministic, class-stratified set of 512 DBpedia test examples is selected
once with a fixed analysis seed. Its source indices, labels, serialized prompts,
content hash, and asset hash are stored. It is evaluation-only and cannot be
used for hyperparameter selection.

Immediately after Task 1, the run stores a compact anchor containing LoRA
factors, scaling values, task-block spans, effective update identity, historical
subspaces, probe logits, and probe loss. Task 2 records at optimizer step 0,
every 10 completed optimizer steps, and final step 625.

For each q/v LoRA layer, the trace stores absolute and relative A/B drift,
effective update drift, old-subspace drift, output perturbation, WRP violations,
and memory. O-LoRA-family traces distinguish historical blocks from the new
Task-2 block. Cross-layer aggregation is based on sums of squared Frobenius
norms before taking a square root or ratio; it never averages per-layer ratios.

At every trace point, the probe evaluation stores anchor-to-current full-vocab
KL on supervised answer positions, teacher-forced Task-1 loss, and deterministic
Task-1 diagnostic accuracy. Official free-generation exact match is evaluated
at step 0 and the final Task-2 step.

## Mechanism Analysis

The four-panel figure reports factor drift, true effective-update drift,
old-subspace effective drift, and functional damage. Spearman correlations are
computed within each cell and summarized across the three seeds. Both ordinary
Spearman and a step-controlled statistic are reported so monotonic training time
cannot alone explain the relationship.

## Projected/SFOR Factorial Ablation

All four variants retain the same historical A-gradient projection. Only
Freeze-B and WRP change:

| Variant | Freeze B | WRP |
|---|:---:|:---:|
| Projected LoRA | No | No |
| Projected+WRP | No | Yes |
| Projected+Freeze-B | Yes | No |
| SFOR | Yes | Yes |

Projected LoRA and SFOR reuse existing Qwen3-8B Order-1 main outcomes only after
their resolved shared-protocol and method-behavior signatures match the new
contract. The two missing variants run all four tasks for three seeds, producing
six new cells. Their Task-2 training also records the mechanism trace, so no
separate duplicate cells are required.

The ablation table reports AA, LA, BWT, FM, Task-2 old-subspace drift, old-logit
KL, Task-1 loss/accuracy change, training time, peak allocated memory, and final
trainable parameter count.

## Execution and Storage

The first Projected+WRP seed-42 run is a counted gate. Expansion requires finite
traces, the expected 64 Task-2 trace points, an unchanged shared protocol hash,
correct Freeze-B/WRP behavior, and valid final Standard CL metrics. Remaining
cells are dynamically scheduled on free GPUs 1, 2, and 3 with one cell per GPU.
Status is checked no more often than every 20 minutes unless a process exits.

Completed cells are compacted only after artifact and checksum verification.
Retained artifacts are the Task-1 compact anchor, final adapter, metrics,
predictions required for reported scores, probe parquet files, manifest,
resolved configuration, checksums, and logs. Large optimizer training-state
snapshots may be removed after the cell is complete and no resume is required.

## Acceptance Criteria

- No new recipe or report contains Projected LoRA+BSR.
- All probe samples and anchors are hash-bound and reproducible.
- The four ablation strategies pass parameter-freezing and post-step WRP tests.
- O-LoRA block-aware effective updates match explicit dense reconstruction.
- Every completed trace has finite values and the expected step schedule.
- Existing main results are reused only when protocol and behavior signatures
  match; otherwise only the mismatched three-cell group is rerun.
- The final report identifies reused versus newly executed cells and reports
  wall time, GPU time, memory, artifact paths, commit, tree, and deployment hash.
