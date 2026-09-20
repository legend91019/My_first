# Faithful Standard CL v3 Main Release Design

## Status And Scope

This design was approved on 2026-08-03. The current implementation scope is
limited to three stages: migrate shared main/validation/reporting code to the
faithful v3 contract, verify the complete code and 288-cell dry-run, and deploy
the exact committed source to the existing remote workspace. This scope does
not execute the 40 validation cells, any new baseline gate, or the 288-cell main
grid.

Existing data, models, runs, logs, failed runs, and the five completed v3 anchor
cells are immutable. The branch remains `feat/faithful-baselines-bsr` and is not
merged or discarded.

## Canonical Experiment Definition

Python remains the executable grid definition. The revision YAML files are
retained as declarative mirrors and must be checked against the Python grid by
tests so they cannot become a second conflicting source of truth.

The main recipe contains exactly 288 cells: 16 ordered methods, two Qwen3 Base
models, three orders, and seeds 42/2026/38. Every cell uses
`official_cl_benchmark_v3`, `main_outcomes`, rank 8, alpha 32, dropout 0.1,
Q/V targets, one epoch, microbatch 1, accumulation 8, learning rate 1e-4,
weight decay 0, constant scheduling, input length 512, evaluation batch size 4,
50 generated tokens, and free greedy generation. The official literal prompt,
semantic labels, normalized whole-string exact match, train caps
10,000/5,000/10,000/4,000, and 7,600 test rows per task come from the frozen v3
benchmark preset rather than duplicated grid overrides.

`Projected LoRA + BSR` remains the single `sfor` row. No alias or YAML entry may
create a seventeenth method.

## Selection Contract

Validation cells move to `official_cl_benchmark_v3`, Order-1, Qwen3-4B, seed 42,
and deterministic 10% holdouts drawn only from official training rows. They use
the literal prompt and never load or score test rows. Six methods use frozen
official/predeclared values; the remaining ten keep their existing four
candidate grids without expansion.

Selection lock schema version 2 binds the lock to the benchmark name, protocol
hash, official asset hash, split seed and fraction, split hash, deployment
identity, and every selected method record. Each method record contains the
selection mode, candidate ID, resolved method-config hash, source run/config
hash, selected overrides, and source deployment identity. Lock validation
rejects schema 1, `standard_cl_4`, v1/v2 identities, missing fields, mismatched
assets, and any lock whose contract differs from the target main cells.

The selection implementation is completed and tested in this scope, but the
lock is not generated until the later 40-cell validation phase. Main execution
therefore remains intentionally blocked after deployment.

## Reporting Contract

A dedicated main-table aggregator accepts only complete v3 cells sharing one
protocol/asset contract. For every model, method, and order it requires exactly
the three declared seeds, rejects duplicates and non-finite or incomplete
matrices, and emits mean plus sample standard deviation for AA, LA, BWT, FM,
invalid count, and invalid rate. `Avg` is the arithmetic mean of the three
order means and is never computed by pooling nine cells.

Resource aggregation retains per-cell evidence and emits training, evaluation,
and total wall time; GPU-hours and hardware; peak allocated/reserved memory;
optimizer steps and examples; replay, Fisher, teacher/auxiliary, SVD, and GORP
costs; trainable/stored parameters; and task-wise final rank/capacity. Missing
resource fields are hard errors for main-table inputs rather than silently
invented values.

## Verification And Stop Rules

Tests are written before implementation and must first fail for the old
`standard_cl_4` grid, schema-1 lock acceptance, and per-cell-only reporting.
Targeted tests, the full pytest suite, Ruff, `git diff --check`, and a main
dry-run must pass. The dry-run auditor requires exactly 288 cells, 18 cells per
method, the complete axes, the v3 protocol values, no mechanism probes, and no
duplicate SFOR row.

Any test failure, non-288 dry-run, old benchmark, incomplete protocol identity,
or selection-lock cross-protocol acceptance stops deployment. No experiment is
started in this scope.

## Exact Remote Deployment

The remote workspace is not converted into a Git worktree. After local tests
pass, a committed tracked-file archive is created from the exact local commit.
Only tracked source/config/test/documentation files are updated in
`/home/znsoft/my_first_formal_repo_faithful_v1`; runtime asset directories are
excluded and preserved.

`DEPLOYMENT.json` records the local commit SHA, Git tree SHA, archive SHA-256,
deployment timestamp, and a deterministic tracked-file manifest. Remote hashes
must match the committed archive before tests run. The remote full pytest suite
and 288-cell dry-run then run with the declared remote Python. Local and remote
deployment identities must match exactly.

## Later Execution Boundary

After a separate code review, the next window may run the 40 v3 validation
cells, generate and audit the schema-2 selection lock, rerun any affected
anchor, and then gate the remaining eleven methods. Physical GPUs 0, 1, 2, and
3 may be used only when individually confirmed idle, with at most one cell per
GPU and no process termination. Launched cells need only PID, log path, and an
estimated completion time; continuous monitoring is not required.
