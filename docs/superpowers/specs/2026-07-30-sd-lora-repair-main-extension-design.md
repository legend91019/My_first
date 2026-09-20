# SD-LoRA Repair And Main Extension Design

## Goal

Repair the audited protocol and implementation defects without changing the shared
training budget, then replace the invalid SD-LoRA rows and add IncLoRA and Mature
SFOR to the numerical main table.

## Scientific Contract

- All main cells use Qwen3-4B Base or Qwen3-8B Base, `standard_cl_4`, orders
  `order_1`/`order_2`/`order_3`, seeds 42/2026/38, rank 8, alpha 16, one epoch,
  and the same optimizer, per-task scheduler, datasets, and optimizer-step budget.
- No result produced by the defective SD-LoRA implementations may satisfy a
  corrected cell. Corrected runs use code/config provenance distinct from the old
  deployment while preserving old artifacts for audit.
- IncLoRA and Mature SFOR are fixed-protocol methods. They do not receive
  validation-selected coefficients and must carry immutable selection metadata.
- Fixed-total-rank task-block controls use rank 2 and alpha 4 so LoRA scaling stays
  at 2. Validation-selected methods inherit the same locked values as main runs.

## SD-LoRA State Transition

The training-time current block remains `g * BA`. On promotion, the block becomes
the normalized historical direction `g_hist * BA/(||A||F ||B||F)`. To preserve the
represented function exactly, promotion sets `g_hist = g * ||A||F ||B||F` using
the actual current A/B block. The promoted gate is detached and frozen. A zero or
non-finite norm is rejected because no finite compensation can preserve the
parameterization safely. Resume reconstructs historical gates as frozen parameters
and the current gate as trainable.

## Historical Feature Resume

`HistoricalFeatureCollector` owns a serializable CPU state containing its sample
budget and the retained per-layer feature chunks. Stage checkpoints store this
state next to projectors. On resume, the runner restores the collector before the
next task attaches hooks. This preserves all pre-interruption feature evidence, so
the next projector is identical to an uninterrupted run for identical subsequent
features.

## Protocol Hardening

Classification parsing obtains labels from the benchmark task schema rather than
test references. Completed-cell skipping requires the expected cell command/config
identity plus required complete artifacts, and refuses stale/incompatible results.
Teacher forwards for LwF/CL-LoRA are counted as auxiliary forwards. Historical
parameter invariance is reported from the strategy assertion instead of a constant.
Prepared-data preflight verifies configured counts and content fingerprints already
available in the lock; it never downloads or rewrites assets.

## Main Grid And Execution

The main method registry adds `inc_lora` and `mature_sfor`, yielding 16 methods and
288 total canonical main cells. The scoped remote launch contains exactly 72 cells:
18 corrected SD-LoRA, 18 corrected SD-LoRA+BSR, 18 IncLoRA, and 18 Mature SFOR.
Two serial slice runners split these cells across physical GPU 0 and GPU 3. A GPU
is used only after confirming it is idle, and each runner stops on its first error.

## Verification

Every behavior change starts with a focused regression test that is observed
failing for the audited reason. Focused tests, the complete CPU suite, Ruff, dry-run
cell/config audits, remote pytest, asset verification, and the first corrected cell
must all pass before the full queue is considered healthy.
