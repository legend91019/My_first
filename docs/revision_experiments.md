# 大修实验映射 / Revision Experiment Map

## 中文说明

### 实验组与原论文关系

| Revision recipe | 单元数 | 目的 | 对应原论文 |
| --- | ---: | --- | --- |
| `pilot` | 3 | 0.6B、单 seed，验证端到端生命周期 | 新增预检 |
| `screening` | 14 | 4B、单 seed，验证全部主表方法 | 新增预检 |
| `baseline_validation` | 40 | 10 个可调方法各 4 个候选，仅用训练集 holdout | 公平调参 |
| `references` | 36 | 单任务 LoRA 与联合 LoRA reference，含与主表匹配的 `standard_cl_4` | 新增；用于 Intransigence |
| `main` | 252 | 4B/8B、三种 order、14 种方法、三 seed | 修正后的主结果表 |
| `fixed_total_rank` | 252 | task-block 总 rank 匹配敏感性 | 独立敏感性分析 |
| `mechanism` | 9 | 4B TRACE，高频真实更新与旧任务伤害 probe | 替换并扩展原 Figure 2 |
| `ablation` | 84 | 分离 freeze-B、gradient projection、WRP、expansion | 重做原 Table 12 |
| `stability_plasticity` | 0 | 从 `main + references` 画 LA/BWT 与 -I/BWT | 替换原 Figure 6 |
| `scaling` | 60 | Qwen3 同家族五尺寸、配对相对 rank | 重做原 Figures 7-8 |
| `long_horizon` | 15 | 4B、15 任务 | 重做原 Figures 4-5 |
| `capacity` | 60 | rank 2/4/8/16/32 | 重做原 Figure 9 |
| `full_references` | 12 | 单任务/联合 full-FT reference | 新增上界 |
| `sculpting_baseline` | 12 | SeqFT 对 Adaptive SVD | 新增直接来源基线 |

`revision/all` 当前展开 849 个命令，其中包含 pilot、screening、validation 和敏感性实验。单任务 reference
的一个 cell 内部会从相同基础模型分别训练五次，因此不能把 cell 数直接当作等价
训练次数。

### 推荐顺序与停止条件

1. `pilot`：三种方法都必须完成；检查 loss、rank、score matrix、probe 和断点文件。
2. `screening`：仅跑 seed 42；若某方法不稳定，先修配置，不进入三 seed 主表。
3. `references`：先得到每任务单独学习上界，之后才能计算 Intransigence。
4. `main`：完成 4B 后先聚合，再决定是否提交 8B。
5. `mechanism` 与 `ablation`：用于回答因果链和组件贡献，不由主表结果替代。
6. `scaling`、`long_horizon`、`capacity`：主结论稳定后再跑。
7. `full_references` 与 `sculpting_baseline`：显存和总耗时最高，最后执行。

任一组缺 seed、出现 NaN、不同 seed 使用不同资产 lock，或 score matrix 有空的已学
任务单元时，不进入下一组。

### Scaling 设计

全部模型来自 Qwen3 Dense Base 家族，使用相同 tokenizer 范式、相同数据、优化器、
训练预算与超参数搜索预算。主 scaling 不混入 4-bit 32B。LoRA rank 按
`rank / hidden_size` 近似恒定配对：

| Model | Hidden size | Rank |
| --- | ---: | ---: |
| Qwen3-0.6B-Base | 1024 | 4 |
| Qwen3-1.7B-Base | 2048 | 6 |
| Qwen3-4B-Base | 2560 | 8 |
| Qwen3-8B-Base | 4096 | 13 |
| Qwen3-14B-Base | 5120 | 16 |

这不是逐模型调参；所有方法使用同一映射。32B 可单独做 4-bit stress test，但必须
单独报告，不能与上表拟合为同一 scaling 曲线。

### 粗略 GPU 时间

在没有 pilot 实测吞吐前，只给区间：一张 A100 80GB 跑完整筛选后网格约 4-7 周；
四张独占 A100 约 14-24 天。RTX 6000 Ada 48GB 单卡约 6-10 周，并且 4B full-FT
可能因 AdamW 状态和长序列显存不足而需要 gradient checkpointing 或移到 A100。

最终排期必须用 pilot 的实际 `seconds / optimizer step` 与 evaluation tokens/s 更新：

```text
cell_hours = train_steps * seconds_per_step / 3600 + evaluation_hours
wall_days  = sum(cell_hours) / (24 * usable_gpu_count * utilization)
```

建议利用率按 0.75-0.85 估计，不按理论 100% 计算。

正式 manifest 分开记录 training wall time 与 evaluation wall time，并记录 GPU 型号、
数量、可见设备、精度、总显存、peak allocated/peak reserved、optimizer steps、训练样本、
当前可训练/累计存储参数，以及 auxiliary forwards、Fisher 样本、SVD 次数与 GORP 矩阵
规模。GPU-hours 由实测总时间乘实际 GPU 数计算，不能用理论峰值替代。

## English

### Groups and Paper Mapping

The revision separates pipeline validation, matched `standard_cl_4` references, main comparisons,
mechanism evidence, ablations, scaling, long-horizon behavior, capacity, and
full-parameter controls. The table above is normative; the matching auditable
files are under `configs/experiment/revision/`.

Hyperparameter selection contains 40 validation cells: four candidates for
each of ten tunable methods, using deterministic training holdouts only. The
corrected primary grid contains 252 main-table cells: 14 methods x 2 models x
3 orders x 3 seeds. The old 180-cell results used the previous shared scheduler
and baseline definitions; they are diagnostic only and must not be merged with
the corrected table. The 252-cell fixed-total-rank sensitivity is scheduled
separately and is not a prerequisite for the corrected primary table.

After all 40 validation cells complete, freeze the selected candidates before
starting any main-table cell:

```bash
python scripts/build_validation_selection.py \
  --runs-root runs \
  --output reports/validation_selection.json
python scripts/run_revision_slice.py \
  --recipe main \
  --selection-lock reports/validation_selection.json \
  --execute
```

The selection builder requires four complete canonical candidates per tunable
method, finite validation AA, one shared deterministic split hash, and no test
artifacts. Formal `main` execution refuses to start without a complete lock.
The training runner repeats this check so direct CLI invocation cannot bypass
the launcher gate. Dry-runs remain lock-free for protocol inspection.

`revision/all` expands 849 commands including pilot and screening cells. A
single per-task-reference cell trains five independently initialized copies,
so raw cell count is not equivalent to training cost.

### Execution Order

Run pilot, screening, LoRA references, 4B main, 8B main, mechanism, ablation,
scaling, long horizon, capacity, full references, and Sculpting in that order.
Do not advance when a seed is missing, a learned-task matrix entry is empty,
values are non-finite, or asset locks differ across seeds.

### Scaling Protocol

The main scaling test uses only unquantized Qwen3 Dense Base models and a
single tokenizer/training protocol. Ranks 4/6/8/13/16 approximately preserve
`rank / hidden_size` for 0.6B/1.7B/4B/8B/14B. Qwen3-32B is a separate 4-bit
stress test and must not be fitted into the same curve.

### Runtime Budget

Before measuring the pilot, budget roughly 4-7 weeks on one A100 80GB or
14-24 days on four dedicated A100s. A single RTX 6000 Ada 48GB is roughly a
6-10 week plan and may not fit the 4B full-FT controls without memory-saving
changes. Replace these ranges with measured training and generation throughput
after pilot completion.

Each run reports training wall time and evaluation wall time separately, plus
GPU-hours, GPU model/count/visibility, precision, total memory, peak allocated
and reserved memory, optimizer steps, examples, trainable/stored parameters,
auxiliary forwards, Fisher examples, and SVD costs. GORP additionally reports
full-rank versus low-rank trainable parameters, SVD duration, ranks, shapes,
and peak matrix size. Final scheduling estimates must use measured family-level
pilots rather than speculative peak-throughput figures.
