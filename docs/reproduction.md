# Reproduction Protocol / 复现协议

## 中文说明

仓库保留两条不可混合的轨道：

- `paper/*`：第一次投稿的历史实验。
- `revision/*`：Qwen3、官方 CL_Benchmark、扩展 baseline 和机制实验。

旧 `standard_cl_4` 数字标签结果只作 stress test。正式 Standard CL v3 使用
官方语义标签、O-LoRA 字面 prompt、自由 greedy generation、官方 normalized
exact match 和每任务完整 7,600 条测试集。非法输出计错并披露。

主表固定为 Qwen3-4B/8B、16 方法、三个 order、seed 42/2026/38。共享设置是
rank 8、alpha 32、dropout 0.1、q_proj/v_proj、1 epoch、micro batch 1、
gradient accumulation 8、AdamW 1e-4、weight decay 0、constant scheduler、
max input 512、eval batch 4、max new tokens 50。Scaling 和
fixed-total-rank 是独立敏感性实验，不得与主表聚合。

每个正式 run 必须包含：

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

机制实验还应包含 probe parquet。恢复运行必须匹配 resolved config、模型/数据
lock、schema-3 selection lock 和部署身份。正式启动前逐文件复核
`DEPLOYMENT.json`。不同 lock、asset 或 commit/tree/archive 的 cells 不得聚合。

本地和远端测试只能证明协议与实现行为，不能代替 GPU 数值复现。未运行的 cell
保持 missing，不得用论文数字或旧结果填充。

## English

The preserved `paper/*` track and the Qwen3 `revision/*` track are not
mixable. Faithful Standard CL v3 uses official semantic labels, the literal
O-LoRA prompt, free greedy generation, official normalized exact match, and
all 7,600 test rows per task. Invalid generations count as errors and remain
reported.

The main grid is Qwen3-4B/8B, 16 methods, three orders, and seeds
42/2026/38. Shared settings are rank 8, alpha 32, dropout 0.1, Q/V targets,
one epoch, micro batch 1, gradient accumulation 8, AdamW at 1e-4, weight
decay 0, constant scheduling, max input length 512, evaluation batch 4, and
50 generated tokens. Scaling and fixed-total-rank are separate sensitivity
experiments.

Every completed run retains its resolved config, manifest, stage state, raw
predictions, task matrix, summary, and checksums. Resumption and aggregation
must match model/data locks, the schema-3 selection lock, and the verified
deployment identity. Tests establish protocol behavior, not numerical
reproduction; missing cells remain missing.

## Current Qwen3 experiment entry points

The following commands are the reproducibility surface for the experiments
completed during the revision. They default to dry-run; add `--execute` only
after checking GPU ownership and supplying the verified `DEPLOYMENT.json`.

```bash
# Inspect the exact 12-cell Projected/SFOR mechanism cohort.
PYTHONPATH=src python scripts/run_sfor_family_trace_v1.py

# Run one counted gate cell after deployment verification.
PYTHONPATH=src python scripts/run_sfor_family_trace_v1.py \
  --method projected_lora_wrp --seed 42 --execute \
  --deployment-record DEPLOYMENT.json

# O-LoRA intermediate mechanism trace (6 cells, Task 1 -> Task 2).
PYTHONPATH=src python scripts/run_revision_slice.py \
  --recipe olora_component_trace_v1

# O-LoRA intermediate full Standard CL component ablation (6 cells).
PYTHONPATH=src python scripts/run_revision_slice.py \
  --recipe olora_component_ablation_v1

# Full O-LoRA family completion (6 cells: olora and bod_olora).
PYTHONPATH=src python scripts/run_revision_slice.py \
  --recipe olora_component_ablation_completion_v1
```

The completed evidence packages are external to the source checkout and are
not committed because they contain large predictions, adapters, and checkpoints.
A compact package may omit only `training_state.pt`; it must retain manifests,
resolved configs, summaries, task matrices, probes, layer traces, anchors,
predictions, logs, and checksums. Missing cells remain missing and are never
filled with paper numbers.

For a completed bundle, run the structural audit before aggregation:

```bash
PYTHONPATH=src python scripts/audit_experiment_bundle.py \
  --runs-root /diskd/znsoft/sfor_runs/sfor_family_trace_v1_20260828 \
  --recipe sfor_family_trace_v1 \
  --output sfor_family_trace_audit.json
```

Mechanism plots consume raw `task2_steps.parquet` and `layers.parquet` files
directly. These evidence files are intentionally external to this source
checkout (for example, the synchronized Windows package may be under
`D:/Desktop/Research/my_first/数据/mechanism_trace_task2`); pass the actual
local or server paths explicitly. The plotting command validates all 12 cells, the 64-point step grid,
the shared `probe_manifest_hash`, and rejects legacy methods:

```bash
PYTHONPATH=src python scripts/plot_mechanism_family.py \
  --family sfor \
  --raw-root data/mechanism_trace_task2/sfor_family/raw \
  --layers-root data/mechanism_trace_task2/sfor_family/layers \
  --output-root data/mechanism_trace_task2/sfor_family/outputs

# Use the same entry point for an assembled 12-cell O-LoRA family package.
PYTHONPATH=src python scripts/plot_mechanism_family.py \
  --family olora \
  --raw-root /path/to/olora_family/raw \
  --layers-root /path/to/olora_family/layers \
  --output-root /path/to/olora_family/outputs
```
