# Standard Main Protocol / 标准主实验协议

## 中文说明

标准主表只使用只读的官方 `CL_Benchmark` 资产和
`official_cl_benchmark_v3` 命名空间。旧 `standard_cl_4` 使用 Hugging Face
数据、数字标签和自行抽样，只保留为 task-identity-free numeric-label stress
test，不得与 v3 主结果聚合。

任务顺序固定为：

| Order | 任务顺序 |
| --- | --- |
| Order 1 | DBpedia -> Amazon -> Yahoo -> AG News |
| Order 2 | DBpedia -> Amazon -> AG News -> Yahoo |
| Order 3 | Yahoo -> Amazon -> AG News -> DBpedia |

官方训练样本数依次为 10,000、5,000、10,000、4,000；每个任务使用完整的
7,600 条测试样本。Amazon 是五分类语义标签
`very negative / negative / neutral / positive / very positive`，其他任务也使用
官方语义类别。prompt 使用 O-LoRA 字面模板，评估使用自由 greedy generation
和官方 normalized exact match；非法输出计错并单独披露，不要求非法率为零。

共享配置为 rank 8、alpha 32、dropout 0.1、q_proj/v_proj、1 epoch、
micro batch 1、gradient accumulation 8、AdamW、learning rate 1e-4、
weight decay 0、constant scheduler、warmup 0、最大输入长度 512、
评估 batch 4、最大生成长度 50。模型 seed 为 42、2026、38。

主表有 15 种方法、Qwen3-4B/8B、三个 order 和三个 seed，共 270 cells。CL-LoRA 因 causal-LM 忠实度门禁失败而排除。
每个 order 先对三个 seed 计算 mean +/- std，再报告三个 order 的 Avg。
LA、BWT、FM 和非法输出率使用相同聚合边界。

九种可调方法各有四个预声明候选，共 36 个 validation cells，只使用
Qwen3-4B、Order 1、seed 42 的确定性 10% training holdout。Seq-LoRA、
IncLoRA、Replay-5%、Projected LoRA、SD-LoRA 和 Mature SFOR 使用冻结的
论文值/预声明默认值。schema-3 selection lock 绑定所有候选分数、获胜
candidate、source run/config、共享配置、数据资产和部署身份。

正式启动前必须重新校验 `DEPLOYMENT.json` 中每个 tracked file 的大小和
SHA-256。完整主表聚合只接受同一个 selection lock 和同一个
commit/tree/archive 身份下的精确 270-cell 网格；9-cell 方法组只能用于单组聚合。

## English

The standard main table uses only the read-only official `CL_Benchmark`
assets under `official_cl_benchmark_v3`. The legacy `standard_cl_4`
benchmark remains a task-identity-free numeric-label stress test and cannot be
aggregated with v3 results.

Official train sizes are 10,000/5,000/10,000/4,000 and every task uses all
7,600 test rows. Labels are the official semantic classes, including the
five-class Amazon scale. The prompt is the literal O-LoRA template. Evaluation
uses free greedy generation and official normalized exact match; invalid
outputs count as errors and are disclosed rather than forced to zero.

All main methods share rank 8, alpha 32, dropout 0.1, Q/V targets, one epoch,
micro batch 1, gradient accumulation 8, AdamW at 1e-4, weight decay 0,
constant scheduling with no warmup, max input length 512, evaluation batch 4,
and max generation length 50. Seeds are 42, 2026, and 38.

The released main grid is 15 methods x 2 models x 3 orders x 3 seeds = 270 cells.
CL-LoRA remains available as failed causal-LM adaptation evidence but is
excluded from validation selection and the released main table after its v3
fidelity gate showed systematic final-stage cross-task interference.
Each order reports three-seed mean +/- std before the three order means are
averaged. AA, LA, BWT, FM, and invalid-output rates use the same boundary.

Thirty-six validation cells cover four candidates for each of nine tunable methods
on a deterministic Qwen3-4B, Order-1, seed-42 training holdout. The schema-3
selection lock binds every candidate score and source, the deterministic
winner, shared protocol, assets, and deployment identity. Execution rehashes
every deployed tracked file. Full-table aggregation requires the exact
270-cell grid from one lock and one commit/tree/archive deployment; a 9-cell
method group is diagnostic aggregation only.
