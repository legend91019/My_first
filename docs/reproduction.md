# 复现协议 / Reproduction Protocol

## 中文说明

### 两条独立轨道

- `paper/*`：保留第一次投稿的 LLaMA-2/Qwen2.5 实验映射。
- `revision/*`：本次大修的 Qwen3、扩展 baseline、reference、消融和机制证据。

两条轨道不能混合聚合。大修主协议使用 Qwen3-0.6B 至 14B 非量化模型；32B 是
单独的 4-bit stress test。

### 状态分级

| 状态 | 要求 |
| --- | --- |
| 协议覆盖 | recipe、typed config、资产和输出契约完整，dry-run 可展开 |
| 功能复现 | 声明的 GPU cell 实际完成并产生合法 run tree |
| 数值复现 | 三 seed 聚合完成，并达到预先声明的数值/定性判据 |

本地测试只能证明第一层的一部分，不得据此声称论文数值已经复现。

### 固定项

- 训练 seeds：42、2026、38；数据 split seed：42。
- LoRA 默认 rank 8、alpha 16、dropout 0.05、q_proj/v_proj、无 bias。
- AdamW：lr 1e-4、betas (0.9, 0.999)、epsilon 1e-8、weight decay 0。
- effective batch size 8；scheduler 按真实 optimizer steps 计数。
- 5-task classification：每任务 2,000 train / 500 test。
- TRACE：每任务 2,000 train / 250 test。
- evaluation 默认 batch 8，probe 默认每 50 optimizer steps；机制组每 10 步。
- Mature SFOR 初始 rank 8、默认 cap 13；requested growth 与 actual growth 分开记录。

Scaling 是例外：rank 与 hidden size 配对为 4/6/8/13/16，详见
[revision experiment map](revision_experiments.md)。

### 每个 run 必需产物

```text
runs/<run_id>/
  manifest.json
  resolved_config.yaml
  stages/
  predictions/
  metrics/task_score_matrix.csv
  metrics/summary.json
  probes/steps.parquet
  probes/stages.parquet
  checksums.json
```

Reference runs 写 `metrics/reference_scores.csv/json`。恢复运行时必须匹配 resolved
config、model lock、data lock 和代码版本；不同 lock 的 seed 不得聚合。

### 复现边界

非 GPU 验证覆盖配置、网格、数学不变量、数据选择、指标、reference 联结、严格三
seed 聚合和合成图实际渲染。大模型 CUDA、混合精度、量化、吞吐、数值结论与完整
405-cell 审计网格仍需目标硬件验证。未执行单元保持 missing，不能用原论文数字填充。

## English

The repository has two non-mixable tracks: preserved first-submission
`paper/*` recipes and the Qwen3 `revision/*` protocol. Revision models from
0.6B through 14B are unquantized; 32B is a separate 4-bit stress test.

Training seeds are 42/2026/38 and the split seed is 42. Default LoRA and AdamW
settings are fixed as listed above, effective batch size is eight, and
scheduler length counts real optimizer updates. Scaling uses the declared
model-rank pairs instead of the default rank.

Every completed run must contain its resolved config, provenance manifest,
stage state, raw predictions, score matrix, summary, probes, and checksums.
Reference runs additionally emit reference-score files. Runs with different
asset locks or incompatible configurations cannot be aggregated.

Local tests establish protocol behavior, not numerical reproduction. Large
CUDA runs, mixed precision, quantization, throughput, and paper conclusions
remain hardware-deferred. Missing cells must remain missing and are never
filled with first-submission numbers.
