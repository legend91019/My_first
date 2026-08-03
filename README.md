# SFOR Continual-Learning Revision / SFOR 持续学习大修实验

Configuration-driven code for revising **On the Instability of Orthogonal
LoRA in Continual Learning**. This repository keeps the original `paper/*`
recipes, while all new experiments live under `revision/*`.

本仓库用于大修论文 **On the Instability of Orthogonal LoRA in Continual
Learning**。原论文的 `paper/*` recipe 保留不动；所有新模型、基线、消融和机制
证据均位于 `revision/*` 命名空间。旧脚本、旧 CSV 和旧图片不是运行时输入。

## 中文说明

下列命令与文档默认指向大修轨道；英文说明与中文内容采用同一运行契约。

## What Changed / 大修改动

- Qwen3 Dense Base family: 0.6B, 1.7B, 4B, 8B, 14B; 32B is an optional
  4-bit stress model and is not mixed into the unquantized scaling plot.
- Expanded baselines: sequential LoRA, incremental-capacity LoRA, O-LoRA,
  projected LoRA, Replay, LwF, EWC, SFOR, Mature SFOR, single-task/joint
  references, and a full-parameter Adaptive SVD baseline.
- Mechanism probes now measure `A`, `B`, `BA`, task and interval `Delta BA`,
  old-input `Delta(BA)x`, old-subspace energy, logits KL, representation drift,
  and score change. A larger `B` norm is never treated as proof of harm.
- Stability/plasticity plots use immediate acquisition (LA) and
  `-Intransigence` against BWT. Final AA is not used as a plasticity axis.
- Ablations separate B freezing, gradient projection, WRP, and rank expansion.

- 基础模型改为 Qwen3 Dense Base 0.6B/1.7B/4B/8B/14B；32B 仅作为可选 4-bit
  压力测试，不混入非量化 scaling 图。
- 基线扩展为顺序 LoRA、增量容量 LoRA、O-LoRA、Projected LoRA、Replay、
  LwF、EWC、SFOR、Mature SFOR、单任务/联合训练 reference，以及全参数
  Adaptive SVD。
- 机制 probe 不再只看 B 范数，而是同时记录真实 `BA`、`Delta BA`、旧输入上的
  `Delta(BA)x`、旧子空间能量、logits KL、表示漂移和任务分数变化。
- 稳定性-可塑性图改用 LA 与 `-Intransigence` 对 BWT，不再用最终 AA 充当纯
  可塑性指标。

## Install / 安装

Python 3.10+ and a CUDA PyTorch environment are required for real runs.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,quantization]"
```

Training never downloads assets implicitly. Download only the model aliases
you will run; the downloader resolves and locks the official commit locally.

训练命令不会隐式下载模型或数据。只下载需要运行的模型；下载脚本会解析官方
commit，并把 revision 与文件校验和写入本地锁文件。

```powershell
python model/download.py qwen3_0_6b_base
python model/verify.py qwen3_0_6b_base
python data/download.py ag_news --train-samples 2000 --test-samples 500
python data/verify.py ag_news
```

See [model/README.md](model/README.md) and [data/README.md](data/README.md).

## Run Order / 运行顺序

Do not start with the full grid. Expand and run each stage in order:

不要直接启动完整网格。应先 dry-run，再按以下顺序逐组执行：

```powershell
python -m sfor_cl.cli reproduce experiment=revision/pilot --dry-run
python -m sfor_cl.cli reproduce experiment=revision/screening --dry-run
python -m sfor_cl.cli reproduce experiment=revision/references --dry-run
python -m sfor_cl.cli reproduce experiment=revision/main --dry-run
python -m sfor_cl.cli reproduce experiment=revision/mechanism --dry-run
python -m sfor_cl.cli reproduce experiment=revision/ablation --dry-run
python -m sfor_cl.cli reproduce experiment=revision/scaling --dry-run
python -m sfor_cl.cli reproduce experiment=revision/long_horizon --dry-run
python -m sfor_cl.cli reproduce experiment=revision/capacity --dry-run
python -m sfor_cl.cli reproduce experiment=revision/full_references --dry-run
python -m sfor_cl.cli reproduce experiment=revision/sculpting_baseline --dry-run
```

`revision/stability_plasticity` is a postprocessing-only recipe and schedules
no training. `revision/all` expands every training group, including pilot and
screening cells, so it is an audit command rather than the recommended first
launch.

`revision/stability_plasticity` 只做后处理，不产生训练单元。`revision/all`
会连 pilot 与 screening 一起展开，适合审计，不适合第一次直接提交到集群。

第一组主实验可以用可恢复 slice runner 执行。它会按 cell 写日志，完成的 manifest
会自动跳过，失败立即停止：

```bash
PYTHONPATH=src python scripts/run_revision_slice.py \
  --recipe main --model qwen3_4b_base \
  --benchmark official_cl_benchmark_v3 \
  --order order_1 --seed 42 \
  --selection-lock reports/validation_selection.json \
  --deployment-record DEPLOYMENT.json
```

Without `--execute`, this is a dry-run of the sixteen method cells. Formal
execution additionally verifies the schema-3 selection lock and every tracked
file recorded by `DEPLOYMENT.json`, writes one log per cell, skips matching
complete manifests, and stops on the first non-zero exit.

原投稿轨道仍可独立审计：

```powershell
python -m sfor_cl.cli reproduce experiment=paper/all --verify-only
```

## Revised Figures / 新版绘图

```powershell
python plotting/plot_revision.py stability-plasticity --runs runs
python plotting/plot_revision.py mechanism --runs runs
```

Both commands consume only completed standardized runs and write PDF/PNG
outputs. Missing seeds, references, task scores, or required probe columns are
hard errors.

两个命令只读取本仓库的新 run tree，并同时生成 PDF/PNG。缺 seed、reference、
任务分数或 probe 列时会直接失败，不会静默删点。

## Documentation / 详细说明

- [Revision experiment map / 大修实验映射](docs/revision_experiments.md)
- [Baseline lineage / 基线来源](docs/baseline_lineage.md)
- [Revision metrics / 大修指标](docs/revision_metrics.md)
- [Reproduction protocol / 复现协议](docs/reproduction.md)
- [Original paper map / 原论文映射](docs/paper_map.md)

## Verification Status / 验证状态

Local tests verify configuration composition, mathematical invariants,
reference joins, strict three-seed aggregation, and actual synthetic plot
rendering. They do not prove numerical reproduction. CUDA mixed precision,
large-model training, wall-clock estimates, and paper conclusions remain
hardware-deferred until the declared cells finish.

本地测试验证配置组合、数学不变量、reference 联结、严格三 seed 聚合与合成数据
实际绘图，但不等于数值复现。CUDA 混合精度、大模型训练、实际耗时和论文结论都
必须在声明的实验单元跑完后才能确认。

## English

The commands above are the normative revision workflow. The preserved
first-submission grid remains available through `experiment=paper/all`, but
its outputs must not be aggregated with `revision/*` runs.
