# On the Instability of Orthogonal LoRA in Continual Learning

English entry point. For the aligned Chinese guide, see [中文说明](README_zh-CN.md).

This repository contains the anonymous reproduction code for the current paper
draft. It is intended to let another researcher install the environment, prepare
the official Standard CL assets, run lightweight checks, launch the expensive
Qwen3-8B experiments, audit locally generated outputs, and regenerate the
tables and figures consumed by LaTeX.

## 中文说明

中文完整说明见 [README_zh-CN.md](README_zh-CN.md)。本英文入口是规范入口；
两个版本描述同一套复现契约。

## English

## Paper Scope

The active paper studies why factor-level orthogonality in LoRA does not always
imply protection of the composed update. The LoRA convention in this codebase is
`Delta W = s B A`: `A` is the input-side routing/down-projection factor, and `B`
is the output-side factor.

The core diagnostic is **Bilinear Optimization Divergence** (BOD), which measures
anchor-relative historical response in effective-update space. The shared-adapter
intervention is **Semi-Frozen Orthogonal Routing** (SFOR): freeze shared `B`
after Task 1, project the current `A` gradient, and apply post-step Weight
Residual Projection (WRP). The cumulative O-LoRA intervention is **hard
protection**: function-preserving current-block initialization retraction,
current-block `A`-gradient projection, and post-step WRP while historical blocks
remain frozen.

The reproducible paper surface is:

- Qwen3-8B Standard CL with four tasks, task orders `order_1`, `order_2`,
  `order_3`, and seeds `38`, `42`, `2026`.
- Reported main-table methods: Seq-LoRA, Replay, EWC, LwF, Projected-LoRA,
  SFOR, O-LoRA, O-LoRA hard protection, IncLoRA, SD-LoRA, and N-LoRA.
- Projected-LoRA/SFOR component experiments.
- O-LoRA nested hard-protection ablations: retraction only, retraction plus
  `A`-gradient projection, and full hard protection.
- Effective-update regularization and full BSR only as diagnostic controls.
- DBpedia -> Amazon mechanism traces with `D_eff`, `D_old`, `rho_BOD`, KL, and
  WRP violation diagnostics.
- Zero-shot MMLU/general-capability evaluation retained by the paper.
- An approved cross-backbone check on unquantized BF16
  `mistralai/Mistral-7B-v0.3`: Order-1, the five core methods, and seeds
  `38`, `42`, `2026` (15 cells).

Rank/scaling sweeps, 15-task experiments, and InfLoRA experiments may exist as
optional or historical code paths. They are not part of the current paper
reproduction unless a future paper revision reports them. The authoritative
source surface is `configs/reproduction/paper_release.yaml`.

## Repository Structure

- `src/sfor_cl/`: library code for configs, methods, training, evaluation,
  probes, runtime recipes, and reporting.
- `configs/experiment/revision/`: frozen YAML contracts for current revision
  cohorts.
- `scripts/`: command-line entry points for preparation, training slices,
  evaluation, audits, and plotting.
- `tests/`: unit, integration, smoke, and golden tests using synthetic fixtures
  where possible.
- `docs/`: protocol notes, metric definitions, method notes, historical audits,
  and runbooks.
- `model/` and `data/`: documented asset download and verification helpers.
- `plotting/`: figure-generation entry points.

Large artifacts are intentionally external. Do not commit model weights,
checkpoints, predictions, downloaded datasets, compact remote result archives, or
private deployment records.

## Installation

Linux with CUDA is recommended for real Qwen3-8B runs. Windows is suitable for
documentation checks, dry-runs, bundle audits, and most unit tests.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e ".[dev]"
```

PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
python -m pip install -e ".[dev]"
```

For gated Hugging Face models such as Qwen3, authenticate outside the repository.
Use a normal Hugging Face token in your shell or credential store; never write a
real token into code, YAML, logs, README examples, or issue reports.

```bash
huggingface-cli login
export HF_HOME=/path/to/hf-cache
```

## Data Preparation

Training does not silently download assets. Prepare and verify only the model
and benchmark assets you need.

```bash
python model/download.py qwen3_8b_base
python model/verify.py qwen3_8b_base
python model/download.py mistral_7b_base
python model/verify.py mistral_7b_base
python scripts/import_official_cl_benchmark.py --output data/official_cl_benchmark_v1
python scripts/verify_official_cl_benchmark.py --root data/official_cl_benchmark_v1
```

See [model/README.md](model/README.md) and [data/README.md](data/README.md) for
asset lock behavior and checksum expectations.

## Quick start

Run the lightweight checks first:

```bash
PYTHONPATH=src python scripts/verify_paper_release.py \
  --manifest configs/reproduction/paper_release.yaml
PYTHONPATH=src python -m sfor_cl.cli reproduce experiment=paper/all --verify-only
PYTHONPATH=src python scripts/run_revision_slice.py --recipe main --model qwen3_8b_base --method sfor --order order_1 --seed 42
PYTHONPATH=src python scripts/run_olora_hard_protection_v1.py --phase bridge
PYTHONPATH=src python scripts/run_sfor_family_trace_v1.py --method sfor --seed 42
```

The first command expands and audits every current paper recipe without loading
Torch, a model, or a dataset. The second verifies the preserved historical
`paper/*` map. Training commands are dry-runs unless `--execute` is supplied.

## Full experiment grid

Run one counted GPU cell after deployment identity and asset locks have been
verified:

```bash
PYTHONPATH=src python scripts/run_revision_slice.py \
  --recipe main \
  --model qwen3_8b_base \
  --benchmark official_cl_benchmark_v3 \
  --method projected_lora \
  --order order_1 \
  --seed 42 \
  --selection-lock reports/validation_selection.json \
  --deployment-record DEPLOYMENT.json \
  --execute
```

For the paper main table, repeat the command over the reported method set,
orders `order_1/order_2/order_3`, and seeds `38, 42, 2026`. The validation
selection lock and deployment record are generated locally and remain
Git-ignored. Dry-run a method slice before launching it:

```bash
PYTHONPATH=src python scripts/run_revision_slice.py --recipe main --model qwen3_8b_base --method olora --order order_2
```

Projected/SFOR component and mechanism traces:

```bash
PYTHONPATH=src python scripts/run_projected_ablation_v1.py
PYTHONPATH=src python scripts/run_sfor_family_trace_v1.py
```

O-LoRA component, nested hard-protection, and diagnostic BSR controls:

```bash
PYTHONPATH=src python scripts/run_olora_ablation_v2.py
PYTHONPATH=src python scripts/run_olora_hard_protection_v1.py --phase formal
PYTHONPATH=src python scripts/run_revision_slice.py --recipe olora_component_ablation_v1
```

MMLU/general-capability evaluation:

```bash
PYTHONPATH=src python scripts/run_mmlu_general_ability_v1.py --help
```

The isolated O-LoRA hard-protection MMLU extension uses the same Order-1,
three-seed protocol and writes resumable local outputs. Its public path
arguments are portable:

```bash
PYTHONPATH=src python scripts/run_mmlu_hard_protection_v1.py \
  --runs-root /path/to/final-adapter-runs \
  --model-root model/weights/qwen3_8b_base \
  --mmlu-root /path/to/mmlu \
  --output-root runs/mmlu_hard_protection \
  --dry-run
```

The second-backbone comparison is an Order-1, 15-cell grid on the public
`mistralai/Mistral-7B-v0.3` Base model, exposed as `mistral_7b_base`. Its frozen
contract is `quantization: none`, BF16, `official_cl_benchmark_v3`, the five
core methods, Order-1, and seeds `38, 42, 2026`. Except for model identity,
architecture, and tokenizer, it uses the Qwen3-8B main protocol. Inspect the 15
commands before execution:

```bash
PYTHONPATH=src python scripts/run_revision_slice.py \
  --recipe second_backbone_order1_v2 \
  --model mistral_7b_base
```

## Local Outputs And Auditing

This repository publishes code, configs, tests, and documentation only. It does
not ship paper results, predictions, checkpoints, logs, or downloaded datasets.
Locally generated runs should retain manifests, resolved configs, summaries,
task matrices, checksums, and any probe files needed for audit, but they must
remain outside Git.

O-LoRA hard-protection audit:

```bash
PYTHONPATH=src python scripts/audit_experiment_bundle.py \
  --runs-root /path/to/sfor_runs/olora_hard_protection_v1_20260907 \
  --recipe olora_hard_protection_v1 \
  --cell-manifest /path/to/sfor_logs/olora_hard_protection_v1_20260907/cells.json \
  --output olora_hard_protection_audit.json
```

The 2026-09-07 completion audit validates the Order-2/Order-3 hard-protection
completion cells and the matched Order-1 nested controls. The paper's
three-order O-LoRA hard-protection aggregate also depends on the earlier
Order-1 hard-protection cohort. Do not quote the nine-run aggregate from this
repository unless both sources' raw `summary.json` and `task_score_matrix.csv`
files are present and audited together.

Mechanism-family plots:

```bash
PYTHONPATH=src python scripts/plot_mechanism_family.py \
  --family sfor \
  --raw-root /path/to/sfor_family/raw \
  --layers-root /path/to/sfor_family/layers \
  --output-root outputs/sfor_family
```

Report/table generation:

```bash
PYTHONPATH=src python scripts/report.py --help
PYTHONPATH=src python scripts/audit_faithful_cell.py --help
```

## Metric definitions

- `AA`: final average accuracy over the learned tasks.
- `LA`: immediate learning accuracy after each task is acquired.
- `BWT`: average final-minus-acquisition change on previous tasks; values
  closer to zero indicate less forgetting.
- `FM`: signed forgetting,
  `max_{t in {i,...,N-1}} a_{t,i} - a_{N,i}` averaged over old tasks. It may be
  negative under positive transfer.
- `D_eff`: task-anchor effective-update drift.
- `D_old`: historical-subspace response.
- `rho_BOD`: `D_old / (D_eff + eps)`, reported as a percentage in the paper.
- `WRP violation`: protected-subspace residual before or after post-step
  projection.

All paper means use the declared seed set, and sample standard deviations use
`ddof=1` when `n=3`.

## Expected outputs

Each complete run directory has this shape:

```text
runs/<run_id>/
  manifest.json
  resolved_config.yaml
  stages/
  predictions/
  metrics/task_score_matrix.csv
  metrics/summary.json
  checksums.json
```

Mechanism traces additionally include `probes/task2_steps.parquet`,
`probes/layers.parquet`, and `probes/probe_manifest.json`.

## Troubleshooting

- CUDA out of memory: reduce concurrent jobs first; do not change rank, alpha,
  targets, order, seed, or training length for a paper cell.
- Qwen3 access denied: confirm Hugging Face access and cache location outside
  the repository.
- Audit reports missing cells: rerun or restore the local cell; do not fill
  missing rows with paper numbers.
- Aggregate identity mismatch: verify `DEPLOYMENT.json`, model/data locks,
  selection lock, and `resolved_config.yaml` before resuming.
- MMLU differences: the paper uses final Order-1 checkpoints and zero-shot
  evaluation without MMLU tuning.

## Release And Privacy

Do not commit `.env` files, Hugging Face tokens, SSH hosts, private keys,
remote-machine names, local absolute user paths, downloaded datasets, model
weights, checkpoints, prediction dumps, `training_state.pt`, or result archives.
Use placeholder paths such as `/path/to/...` in docs and issues.

Before publishing, run tests, dry-runs, local output audits, `git diff --check`,
and `scripts/package_committed_source.py`; the packager rejects tracked results,
downloaded assets, credentials, and private machine paths.

## Citation And License

The code is released under the MIT License. Citation metadata is in
[CITATION.cff](CITATION.cff). The repository remains anonymous for review; cite
the paper title rather than author identity during anonymous review.
