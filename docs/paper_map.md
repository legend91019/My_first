# 论文产物映射 / Paper Artifact Map

## 中文说明

下表描述实验定义，而不是保存的论文结果。除确定性产物外，每个运行单元都使用
种子 42、2026、38 展开。

| Recipe | 论文产物 | 主要实验轴 |
| --- | --- | --- |
| `classification_scale_depth` | Tables 1, 3-6; Figure 3 | 3B/7B、各方法、1/3 epochs |
| `trace_scale_depth` | Tables 2, 7-9 | 3B/7B、各方法、1/3 epochs |
| `micro_dynamics` | Figure 2 | 3B/7B、O-LoRA/SFOR/Mature SFOR |
| `component_ablation` | Table 12 | Base SVD、冻结 B、WRP、scheduler |
| `classification_orders` | Tables 10-11 | 三组论文任务顺序、1/3 epochs |
| `trace_orders` | Tables 13-19 | 原始、轮转与逆序 |
| `orthogonal_budget` | Figure 6 | 正序/逆序；k=2,5,10,15,20 |
| `long_horizon_15` | Figures 4-5 | 15 个分类任务 |
| `extreme_scale_probes` | Figures 7-8 | Qwen2.5 32B 与 1.5B |
| `lora_rank_ablation` | Figure 9 | ranks 8, 64, 128 |
| `sd_lora_comparison` | Appendix E | 分类/TRACE、1/3 epochs、3B/7B |
| `framework_diagram` | Figure 1 | 维护的流程图几何 |

```powershell
python -m sfor_cl.cli reproduce experiment=paper/all --dry-run
python -m sfor_cl.cli reproduce experiment=paper/all --verify-only
```

第一条命令打印全部解析后的运行单元；第二条在不导入机器学习栈、不下载资产的
前提下检查论文产物覆盖。

## English

The table describes experiment definitions, not stored paper results. Every
stochastic cell expands over seeds 42, 2026, and 38.

| Recipe | Paper artifacts | Primary axes |
| --- | --- | --- |
| `classification_scale_depth` | Tables 1, 3-6; Figure 3 | 3B/7B, methods, 1/3 epochs |
| `trace_scale_depth` | Tables 2, 7-9 | 3B/7B, methods, 1/3 epochs |
| `micro_dynamics` | Figure 2 | 3B/7B, O-LoRA/SFOR/Mature SFOR |
| `component_ablation` | Table 12 | Base SVD, B freeze, WRP, scheduler |
| `classification_orders` | Tables 10-11 | three paper task orders, 1/3 epochs |
| `trace_orders` | Tables 13-19 | original, rotated, and reverse orders |
| `orthogonal_budget` | Figure 6 | forward/reverse; k=2,5,10,15,20 |
| `long_horizon_15` | Figures 4-5 | 15 classification tasks |
| `extreme_scale_probes` | Figures 7-8 | Qwen2.5 32B and 1.5B |
| `lora_rank_ablation` | Figure 9 | ranks 8, 64, 128 |
| `sd_lora_comparison` | Appendix E | classification/TRACE, 1/3 epochs, 3B/7B |
| `framework_diagram` | Figure 1 | maintained diagram geometry |

```powershell
python -m sfor_cl.cli reproduce experiment=paper/all --dry-run
python -m sfor_cl.cli reproduce experiment=paper/all --verify-only
```

The first command prints every resolved run cell. The second verifies artifact
coverage without importing the ML stack or downloading assets.
