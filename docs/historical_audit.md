# Historical Implementation Audit

The historical directories were used only to recover intent. They are not
dependencies of this repository and were not modified.

## Findings

- Experiment scripts contain hard-coded local paths and copied trainer/model
  sources rather than composable configuration.
- Large portions of the two historical directories are duplicated, with fixes
  applied to only one copy.
- `ours_mature/trainer_ours.py` freezes every B column after expansion,
  including newly appended columns. This prevents the intended current-task B
  learning.
- `ours_mature_new/trainer_ours.py` instead masks historical B gradients and
  permits new B columns to train; this matches the paper semantics used here.
- `ours_mature/run_experiment0.sh` passes `--max_k` and `--grad_acc` to an
  older trainer that does not accept those arguments.
- A newer scheduler computes length from raw batches rather than optimizer
  steps after gradient accumulation.
- Base-SVD variants disagree on whether current-task or historical-task
  features define the projector. This repository fixes the source to
  historical tasks.
- A historical classification evaluator computes token accuracy. The paper
  protocol requires one parsed label and sample-level accuracy.
- Model revisions, dataset revisions/fingerprints, selected indices, package
  versions, and run-level checksums were not consistently recorded.
- Mature-SFOR shell parameters and implementation snapshots disagree about
  rank growth. This repository uses the paper interpretation: initial rank 8,
  cap 13, model-specific requested increments, and explicit requested versus
  actual growth. A cap of 13 does not mean every configuration ends at 13.

## Clean-Room Resolution

The rewrite centralizes lifecycle logic, gives every method a tested strategy
contract, locks external assets, records resolved configuration/provenance,
uses official task metrics, and regenerates reports only from standardized new
runs. No historical checkpoint, CSV, figure, or absolute path is accepted by
the runtime.

