# 绘图程序 / Plotting Programs

## 中文说明

所有图片都从本仓库新生成的标准 run tree 计算，不接受历史 CSV、截图或手填坐标。

原投稿 Figures 1-9：

```powershell
python plotting/plot.py 2 --runs runs --output reports/original/figures
```

大修新增图片：

```powershell
python plotting/plot_revision.py stability-plasticity --runs runs
python plotting/plot_revision.py mechanism --runs runs
```

稳定性程序读取 `revision/main` 的 score matrix，并按 model、benchmark、seed 精确
联结 `revision/references` 的单任务 LoRA 分数。机制程序只读取
`revision/mechanism` 的高频 step/stage Parquet probes。

每个程序同时输出 PDF 和 PNG，使用 headless `Agg` 后端，可直接在无桌面的 GPU
服务器运行。缺三 seed、reference、列、旧任务 stage 或非有限数值会硬失败。

## English

All figures are computed from standardized outputs created by this repository.
Historical CSV files, screenshots, and hand-entered coordinates are rejected.

`plot.py` preserves the original Figures 1-9 workflow. `plot_revision.py`
renders the revised stability/plasticity and mechanism evidence. The former
joins main runs to exact single-task LoRA references; the latter consumes only
high-frequency revision mechanism probes.

Every command writes PDF and PNG using the headless Agg backend. Missing seeds,
references, columns, old-task stage rows, or non-finite inputs are hard errors.
