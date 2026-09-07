# O-LoRA Hard-Protection Runbook

This runbook prepares training on an A100 and deferred score-matrix evaluation
on a GB10. It does not authorize SSH access, deployment packaging, or paid GPU
execution. Start only from a committed-source archive whose root contains a
matching `DEPLOYMENT.json`.

## Contract

The formal cohort contains exactly 12 Qwen3-8B cells:

- `olora_hard_only`, Order-2 and Order-3, seeds 38, 42, and 2026.
- `olora_retraction_only`, Order-1, seeds 38, 42, and 2026.
- `olora_retraction_projection`, Order-1, seeds 38, 42, and 2026.

All cells use rank 8, alpha 32, dropout 0.1, Q/V adapters, O-LoRA weight 0.5,
tau 0.93, `k_min=4`, `max_k=20`, BF16, AdamW at 1e-4, one epoch, microbatch
1, accumulation 8, and deferred stage evaluation. The effective-update loss
weight is explicitly zero and `probe.enabled=false`. This cohort does not run
mechanism traces or collect drift, KL, or old-task loss-delta probes. The
bridge is one Order-2/seed-42
`olora_hard_only` cell limited to two tasks, 64 training rows per task, and 32
test rows per task.

## Environment Checks

Set deployment-specific paths without editing the recipe:

```bash
export OLORA_PROJECT=/path/to/committed/deployment
export OLORA_PYTHON=/path/to/conda/env/bin/python
export OLORA_RUNS=/diskd/znsoft/sfor_runs
export OLORA_LOGS=/diskd/znsoft/sfor_logs
cd "$OLORA_PROJECT"
```

Verify the source identity, Python environment, model, official dataset, and
GPU ownership before every launch:

```bash
test -x "$OLORA_PYTHON"
test -f DEPLOYMENT.json
test -f model/lock.json
test -f model/snapshots/qwen3_8b_base/config.json
test -f data/official_cl/manifest.json
PYTHONPATH=src "$OLORA_PYTHON" -c "import torch, transformers, peft, datasets"
nvidia-smi
PYTHONPATH=src "$OLORA_PYTHON" -m pytest -q \
  -o cache_dir=/tmp/olora-hard-pytest-cache \
  --basetemp=/tmp/olora-hard-pytest-tmp
```

Do not terminate another user's process. Run one cell per 40 GB GPU. If
several rented GPUs are available, launch disjoint `--order`, `--method`, or
`--seed` filters in separate processes; this reduces wall time but not total
GPU-hours.

## Bridge And Recovery

Generate a definitive one-cell manifest and inspect the command. Its run ID
and config hash include the verified deployment identity:

```bash
PYTHONPATH=src "$OLORA_PYTHON" scripts/run_olora_hard_protection_v1.py \
  --phase bridge --action train \
  --project-root "$OLORA_PROJECT" \
  --runs-root "$OLORA_RUNS/olora_hard_protection_bridge_v1_20260906" \
  --logs-root "$OLORA_LOGS/olora_hard_protection_bridge_v1_20260906" \
  --deployment-record DEPLOYMENT.json \
  --manifest-output "$OLORA_LOGS/olora_hard_protection_bridge_v1_20260906/cells.json"
```

After checking the printed command and GPU, add `--execute`. Training ends
with manifest status `trained` and two complete stage checkpoints, without a
score matrix. Rerun the identical command as the recovery check. A sound run
prints `SKIP complete`; an interrupted run resumes from its latest complete
stage without overwriting it.

## Formal Training

Dry-run all 12 cells and save their machine-readable IDs, final run IDs, full
resolved configs, and config hashes:

```bash
PYTHONPATH=src "$OLORA_PYTHON" scripts/run_olora_hard_protection_v1.py \
  --phase formal --action train \
  --project-root "$OLORA_PROJECT" \
  --runs-root "$OLORA_RUNS/olora_hard_protection_v1_20260906" \
  --logs-root "$OLORA_LOGS/olora_hard_protection_v1_20260906" \
  --deployment-record DEPLOYMENT.json \
  --manifest-output "$OLORA_LOGS/olora_hard_protection_v1_20260906/cells.json"
```

Use the same command with `--execute` for sequential execution. The intended
order is the six main completion cells first, then the six nested ablation
cells. The following filters make that ordering explicit and permit disjoint
GPU assignments:

```bash
# Main completion, three seeds per order.
--phase formal --action train --order order_2 --method olora_hard_only
--phase formal --action train --order order_3 --method olora_hard_only

# Nested Order-1 ablation, three seeds per method.
--phase formal --action train --order order_1 --method olora_retraction_only
--phase formal --action train --order order_1 --method olora_retraction_projection
```

Append the common path, deployment, manifest, and `--execute` arguments from
the full command to each filtered invocation, but omit `--manifest-output`;
the definitive full-cohort manifest was written once by the dry run. To resume after interruption,
rerun the exact same filtered command. Complete `trained` cells are skipped;
partially trained cells resume from their latest complete stage.

## GB10 Evaluation

Transfer the entire trained run directory, including all `training_state.pt`
files, to the GB10. Keep the same committed deployment and the expected
`model/` and `data/official_cl/` layouts. Then dry-run deferred evaluation:

```bash
PYTHONPATH=src "$OLORA_PYTHON" scripts/run_olora_hard_protection_v1.py \
  --phase formal --action evaluate \
  --project-root "$OLORA_PROJECT" \
  --runs-root "$OLORA_RUNS/olora_hard_protection_v1_20260906" \
  --logs-root "$OLORA_LOGS/olora_hard_protection_v1_20260906" \
  --deployment-record DEPLOYMENT.json \
  --manifest-output "$OLORA_LOGS/olora_hard_protection_v1_20260906/cells.json"
```

Add `--execute` after inspection. The evaluator accepts only `trained`
deferred runs, verifies every checkpoint SHA-256, restores every explicit
stage, and writes the lower-triangular predictions, task matrix, and summary.
It checkpoints each evaluated matrix cell, resumes interrupted evaluation,
and refuses to overwrite completed metrics. A finished run has manifest
status `complete`.

For a single run directory, the equivalent command is:

```bash
PYTHONPATH=src "$OLORA_PYTHON" scripts/evaluate_deferred_run.py /path/to/run \
  --deployment-record DEPLOYMENT.json
```

## Outcome Audit And Aggregation

After all 12 GB10 evaluations are complete and the returned run trees match
their `checksums.json` files, run the strict cohort audit:

```bash
PYTHONPATH=src "$OLORA_PYTHON" scripts/audit_experiment_bundle.py \
  --runs-root "$OLORA_RUNS/olora_hard_protection_v1_20260906" \
  --recipe olora_hard_protection_v1 \
  --cell-manifest "$OLORA_LOGS/olora_hard_protection_v1_20260906/cells.json" \
  --output "$OLORA_LOGS/olora_hard_protection_v1_20260906/olora_hard_protection_audit.json"
```

The command fails unless the exact 12-cell grid is complete. Its `outcomes`
section contains four `(method, order)` groups. Each group records the three
seeds, AA, LA (`immediate_acquisition`), BWT, and FM mean/std, the complete
lower-triangular stage-by-task accuracy matrix mean/std, and final per-task
accuracy mean/std. Standard sample standard deviation is used consistently
with the repository's existing three-seed reporting contract.

## Artifact Transfer

Use resumable transfer for the A100-to-GB10 checkpoint handoff and for the
final return. Replace the placeholders only after SSH details are confirmed:

```bash
rsync -a --partial --append-verify -e "ssh -p PORT" \
  USER@HOST:/remote/runs/olora_hard_protection_v1_20260906/ \
  /local/runs/olora_hard_protection_v1_20260906/

# Fallback when rsync is unavailable.
scp -P PORT -r \
  USER@HOST:/remote/runs/olora_hard_protection_v1_20260906 \
  /local/runs/
```

Return `cells.json`, training and evaluation logs, manifests, resolved
configs, all stage checkpoints, predictions, metrics, and checksums. Verify
the returned tree against each run's `checksums.json` before aggregation.

## Time And Cost

Budget 1.48-1.68 A100 PCIe hours per formal training cell. Twelve cells are
17.8-20.1 GPU-hours. At CNY 3.28/hour, the direct estimate is CNY 58-66;
reserve CNY 70-80 for environment setup and bridge contingency. GB10
evaluation time is separate and does not consume the rented A100 budget.

## Waiting For SSH

Before any connection or paid run, obtain the host, port, username and auth
method, remote deployment path, Python or conda environment path, model root,
official dataset root, runs and logs roots, available GPU IDs, and preferred
artifact-return destination.
