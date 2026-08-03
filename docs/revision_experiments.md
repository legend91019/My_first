# Revision Experiment Map / 修订实验映射

## 中文说明

当前正式路径分为三个阶段，不能跳级：

| Recipe | Cells | 用途 |
| --- | ---: | --- |
| `baseline_validation` | 40 | 十种可调方法各四个 training-holdout 候选 |
| `main` | 288 | 16 methods x 2 models x 3 orders x 3 seeds |
| `fixed_total_rank` | 288 | 使用同一 v3 数据协议的独立容量敏感性实验 |

其他 recipe 数量为：`pilot=3`、`screening=16`、`references=36`、
`mechanism=9`、`ablation=84`、`scaling=60`、`long_horizon=15`、
`capacity=60`、`full_references=12`、`sculpting_baseline=12`。
`revision/all` 当前展开 923 条命令，只用于审计，不建议直接执行。

主表与 validation 均使用 `official_cl_benchmark_v3`。旧
`standard_cl_4` 结果不得进入主表。40 个 validation cells 完成后生成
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
门禁。只有全部 16 种方法通过后，才可在用户确认后启动 288-cell 主网格。
Projected LoRA + BSR 就是 SFOR，不重复计数。SD-LoRA、InfLoRA 和 CL-LoRA
必须标为 causal-LM adaptation。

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
部署身份一致的 288 cells 才能使用 `aggregate_main_table`。

## English

The release path is validation, one-cell baseline gates, and only then the
full main grid. `baseline_validation` has 40 cells. `main` has 288 cells:
16 methods x 2 models x 3 orders x 3 seeds. `fixed_total_rank` is a separate
288-cell fixed-total-rank sensitivity study and is not a prerequisite for the
main table; its results must not be merged with the main table. `revision/all`
currently expands 923 commands and is an audit surface,
not a launch command.

Validation and main cells use `official_cl_benchmark_v3`. The 40 validation cells
replace the invalid selection path used by the old 180-cell diagnostic grid;
neither those old selections nor their results may enter v3. The selection
builder requires four complete canonical candidates per tunable method,
finite validation AA, one deterministic training-holdout split, the declared
Qwen3-4B/Order-1/seed-42 axes, one shared trainer/evaluation signature, and one
deployment identity. Its schema-3 lock integrity-binds complete candidate and
winner evidence.

After selection, gate every method first on Qwen3-4B/Order-1/seed-42. Do not
start the complete 288-cell grid without explicit approval. Main aggregation
requires exactly 288 cells from `experiment=revision/main`,
`variant=main_outcomes`, one selection lock, and one verified
commit/tree/archive deployment. Use `aggregate_main_group` for a single
9-cell model/method result and `aggregate_main_table` only for the full grid.

Resource reporting must retain training wall time, evaluation wall time,
GPU-hours, peak allocated and reserved memory, optimizer steps, training
examples, auxiliary forwards, Fisher budget, SVD costs, and capacity growth.
Missing or mixed cells remain errors.
