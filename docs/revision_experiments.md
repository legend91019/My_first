# Revision Experiment Map / 修订实验映射

## 中文说明

当前正式路径分为三个阶段，不能跳级：

| Recipe | Cells | 用途 |
| --- | ---: | --- |
| `baseline_validation` | 36 | 九种可调方法各四个 training-holdout 候选 |
| `main` | 270 | 15 methods x 2 models x 3 orders x 3 seeds |
| `fixed_total_rank` | 288 | 使用同一 v3 数据协议的独立容量敏感性实验 |

其他 recipe 数量为：`pilot=3`、`screening=16`、`references=36`、
`mechanism=9`、`ablation=84`、`scaling=60`、`long_horizon=15`、
`capacity=60`、`full_references=12`、`sculpting_baseline=12`。
`olora_bsr_clean_v1` 是独立的 6-cell 单种子扩展（Qwen3-4B/8B、三个 order、
seed 42），不进入 `main` 聚合。
`olora_component_trace_v1` 和 `olora_component_ablation_v1` 是只包含两个中间体
的独立 O-LoRA 组件实验：`olora_hard_only`、`olora_effective_only`。前者只跑
DBpedia -> Amazon 两任务机制追踪，后者跑完整四任务；每个 recipe 都是 6 cells
（两方法 x 三 seeds），使用新输出根，不能与旧
`olora_ablation_v1/v2`、`olora_bsr_clean_v1` 或 `main` 合并。
`revision/all` 当前展开 1053 条命令，只用于审计，不建议直接执行。

主表与 validation 均使用 `official_cl_benchmark_v3`。旧
`standard_cl_4` 结果不得进入主表。36 个 validation cells 完成后生成
schema-3 lock：

```bash
PYTHONPATH=src python scripts/build_validation_selection.py \
  --runs-root runs \
  --output reports/validation_selection.json
```

lock 必须绑定 Qwen3-4B、Order 1、seed 42、共享 trainer/evaluation 配置、
官方资产 hash、部署身份，以及每种方法四个有限分数和确定性获胜候选。
测试集指标不得参与选择。正式执行还要求部署目录中每个 tracked file 与
`DEPLOYMENT.json` 的 size/SHA-256 一致。

在 validation 后，每种 baseline 先运行 Qwen3-4B/Order-1/seed-42 单 cell
门禁。CL-LoRA 因 causal-LM 忠实度门禁失败而排除；其余 15 种方法使用同一
部署与 selection lock 组成 270-cell 主网格。SFOR 是 Freeze-B + WRP 的
hard-repair 方法；历史 Projected LoRA+BSR 扩展不进入新的论文表格、图或讨论。
SD-LoRA 和 InfLoRA 必须标为 causal-LM adaptation。

```bash
PYTHONPATH=src python scripts/run_revision_slice.py \
  --recipe main --model qwen3_4b_base \
  --benchmark official_cl_benchmark_v3 \
  --order order_1 --seed 42 \
  --selection-lock reports/validation_selection.json \
  --deployment-record DEPLOYMENT.json
```

上面的命令不带 `--execute`，只做 dry-run。正式执行前必须再次检查 GPU
占用和部署 hash；不要终止其他用户进程。

主表结果必须按每个 order 的三个 seed 先求 mean +/- std，再求 Avg。
单个 model/method 的 9-cell 结果使用 `aggregate_main_group`；只有完整且
部署身份一致的 270 cells 才能使用 `aggregate_main_table`。

## English

The release path is validation, one-cell baseline gates, and only then the
full main grid. `baseline_validation` has 36 cells. `main` has 270 cells:
15 methods x 2 models x 3 orders x 3 seeds. CL-LoRA is excluded after its
failed causal-LM fidelity gate. `fixed_total_rank` is a separate
288-cell fixed-total-rank sensitivity study and is not a prerequisite for the
main table; its results must not be merged with the main table. `revision/all`
currently expands 1053 commands and is an audit surface,
not a launch command.
The isolated `olora_component_trace_v1` and `olora_component_ablation_v1`
recipes each contain 6 cells (two methods x three seeds): `olora_hard_only` and
`olora_effective_only`. The trace
recipe trains only the first two tasks; the ablation recipe trains all four.
Their fresh output roots are not mergeable with `main`, the legacy
`olora_ablation_v1/v2` recipes, or `olora_bsr_clean_v1`.

Validation and main cells use `official_cl_benchmark_v3`. The 36 validation cells
replace the invalid selection path used by the old 180-cell diagnostic grid;
neither those old selections nor their results may enter v3. The selection
builder requires four complete canonical candidates per tunable method,
finite validation AA, one deterministic training-holdout split, the declared
Qwen3-4B/Order-1/seed-42 axes, one shared trainer/evaluation signature, and one
deployment identity. Its schema-3 lock integrity-binds complete candidate and
winner evidence.

After selection, gate every method first on Qwen3-4B/Order-1/seed-42. Do not
start the complete 270-cell grid without explicit approval. Main aggregation
requires exactly 270 cells from `experiment=revision/main`,
`variant=main_outcomes`, one selection lock, and one verified
commit/tree/archive deployment. Use `aggregate_main_group` for a single
9-cell model/method result and `aggregate_main_table` only for the full grid.

Resource reporting must retain training wall time, evaluation wall time,
GPU-hours, peak allocated and reserved memory, optimizer steps, training
examples, auxiliary forwards, Fisher budget, SVD costs, and capacity growth.
Missing or mixed cells remain errors.

## Mechanism trace v1 / 机制追踪 v1

当前机制追踪使用 Qwen3-8B、Order-1 和 seeds 42/2026/38。旧的
`mechanism_trace_v1` 输出保留为历史资产，不得与新版家族图混合。论文可复核的
家族实验分别是：O-LoRA family（`olora`、`olora_hard_only`、
`olora_effective_only`、`bod_olora`）和 Projected/SFOR family
（`projected_lora`、`projected_lora_wrp`、`projected_lora_freeze_b`、`sfor`）。
两者都只追踪 DBpedia -> Amazon，并各使用独立的新 namespace；每个家族为 12
cells。O-LoRA component ablation 的完整四任务批次是独立的 6-cell
`olora`/`bod_olora` completion，不与机制 trace 混为一个结果表。

每个机制 cell 使用固定 analysis seed 1729，从官方 DBpedia test 分层选择
512 条只读 probe；新版家族统一使用 alpha=32、dropout=0.1。Task 1 保存 `mechanism_anchor.safetensors`，Task 2 在 step 0、
每 10 steps 和 final step 625 记录 `task2_steps.parquet` 与 `layers.parquet`。
完整词表 KL 只在监督 answer-token positions 上计算，anchor logits 放在 CPU，
GPU 同时只保留一个 probe batch。历史子空间来自 Task-1 training-feature
collector，功能损害来自独立 held-out probe。

```bash
PYTHONPATH=src python scripts/audit_mechanism_trace_v1.py \
  --output reports/protocol/mechanism_trace_v1_audit.json
PYTHONPATH=src python scripts/run_sfor_family_trace_v1.py
PYTHONPATH=src python scripts/run_projected_ablation_v1.py \
  --method projected_lora_wrp --seed 42
PYTHONPATH=src python scripts/run_mechanism_trace_v1.py \
  --method projected_lora --seed 42
```

这些命令默认只 dry-run；实际执行必须增加 `--execute` 并提供当前部署的
`DEPLOYMENT.json`。首个 counted gate 是 Projected+WRP/seed42；其 64 个
Task-2 trace points、有限值、anchor/probe hash、Freeze-B/WRP 行为、标准 CL
指标和资源记录全部通过后，才可把余下 cells 分配到 GPU 1/2/3。

The legacy 15-cell mechanism cohort is archival. The current matched
Projected/SFOR family is a separate 12-cell two-task release with
`alpha=32` and `dropout=0.1`; its counted gate is
`projected_lora_wrp` seed 42. Expansion requires 64 finite Task-2 points and
matching deployment, protocol, asset, probe, and anchor identities. The
O-LoRA family and its six-cell full-sequence completion are separate cohorts.
The previously documented 21-cell release is therefore a historical planning
label, not a current aggregation target.
