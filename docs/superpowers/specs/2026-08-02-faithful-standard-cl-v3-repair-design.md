# Faithful Standard CL v3 Repair Design

## Status

This design records the protocol correction requested and approved on 2026-08-02.
Group A remains paused. Existing v1/v2 data, runs, logs, models, and checkpoints
are immutable historical assets.

## Evidence-Based Verdict

The review's two P1 findings and prompt P2 finding are correct. Official O-LoRA
passes `None` as the test limit, so each four-task test split contributes 7,600
rows. Its trainer calls unconstrained `model.generate` and scores normalized
free text by exact match. Its collator serializes `Task:` and `Dataset:` without
spaces and does not add `Instruction:` or a synthetic `Text:` wrapper.

The audit also found one adjacent scoring mismatch: the current generic class
parser accepts a label embedded in explanatory text, while official normalized
exact match rejects it. v3 therefore needs an official-only exact parser so
legacy stress-test semantics do not change.

## Protocol Identities

- `official_cl_benchmark_v1`: historical free-generation, enhanced-prompt,
  200-row diagnostic.
- `official_cl_benchmark_v2`: historical constrained-generation,
  enhanced-prompt, 200-row closed-set diagnostic.
- `official_cl_benchmark_v3`: faithful main protocol with literal official
  prompt, free greedy generation, normalized exact match, and 7,600 test rows
  per task.

v3 uses `faithful_standard_cl_v3` for both experiment and output namespace. The
shared read-only official asset remains byte-identical and is referenced by its
existing asset hash; protocol identity and completion checks are new.

## Data And Evaluation Flow

The benchmark config selects a named prompt template. Training, stage
evaluation, probes, and reference baselines receive that template explicitly.
The v3 preflight compares training caps to manifest limits and test caps to the
manifest's full `source_row_count`. Free generated text is stored verbatim,
parsed only by normalized whole-label equality, and counted as incorrect and
illegal when it is not exactly one official option.

The strict cell auditor keeps v2's zero-illegal closed-set invariant but, for
v3, validates and reports illegal rows without discarding the cell. Release
decisions can still require a zero rate; the evidence is no longer hidden by
the decoder or by an exception before reporting.

## Diagnostic And Retraining Gates

An evaluation-only diagnostic will restore the final existing v2 Seq-LoRA
checkpoint and compare the same enhanced-prompt checkpoint under 200-row
constrained, 200-row free, and 7,600-row free evaluation. This isolates decoding
and sample-size effects. Literal-prompt v3 checkpoints require retraining, so
Seq-LoRA is retrained first and O-LoRA only after the Seq cell audit passes.
Projected LoRA and SFOR remain blocked until both v3 cells pass.

## Verification

Golden tests freeze all four official collator prompt SHA-256 values, source
row counts, orders, prompt identity, decoding mode, namespace, exact-match
behavior, illegal-output accounting, and old/new run-ID separation. Full
pytest, asset verification, config dry-runs, remote GPU/process checks, and a
fresh cell audit are mandatory before any training launch.
