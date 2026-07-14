# SFOR 持续学习复现 / SFOR Continual-Learning Reproduction

## 中文说明

这是论文 **On the Instability of Orthogonal LoRA in Continual Learning**
的净室、配置驱动复现仓库。SeqFT、EWC、Base SVD、O-LoRA、SFOR、Mature
SFOR 和 SD-LoRA 共用同一套持续学习训练引擎；历史脚本、旧 CSV、旧图片和旧结果
都不是运行时输入。

### 复现范围

- 5 任务与 15 任务分类序列
- 异构 TRACE 序列
- 论文实际使用的三组种子：42、2026、38
- 通过命名 recipe 覆盖 Tables 1-19 和 Figures 1-9
- 样本级分类准确率与 TRACE 任务专属指标
- SFOR 梯度投影/WRP，以及 Mature SFOR 自适应投影/有界 SOBE
- 运行清单、资产锁、原始预测、分数矩阵、Parquet probes、校验和、三种子聚合、
  PDF/PNG 图片和 CSV/LaTeX 表格

### 安装

完整实验需要 Python 3.10 或更高版本，以及支持 CUDA 的 PyTorch 环境。论文配置
默认使用 4-bit 量化。

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,quantization]"
```

训练命令不会自动下载模型或数据。必须先显式准备并校验资产：

```powershell
$env:HF_TOKEN = "your-hugging-face-token"
python model/download.py llama2_7b_hf
python model/verify.py llama2_7b_hf
python data/download.py ag_news --train-samples 2000 --test-samples 500
python data/verify.py ag_news
```

LLaMA-2 需要预先接受 Meta 许可证。公开 Qwen 快照通常不需要 token。详细说明见
[模型说明](model/README.md)和[数据说明](data/README.md)。

### 运行前检查

不加载 Torch，仅解析一项实验：

```powershell
python -m sfor_cl.cli run model=qwen2_5_3b_instruct method=mature_sfor benchmark=trace seed=2026 --dry-run
```

审计完整论文网格：

```powershell
python -m sfor_cl.cli reproduce experiment=paper/all --verify-only
python -m sfor_cl.cli reproduce experiment=paper/all --dry-run > run_plan.json
```

当前注册表按论文原文轴展开为 364 个可审计单元。删除 `--dry-run` 即可执行已准备
好的单元。真实运行写入 `runs/<run_id>/`，配置或资产锁不一致时拒绝恢复。

### 绘图

图片由程序生成，不复制历史图片或坐标：

```powershell
python plotting/plot.py 2 --runs runs --output reports/figures
```

Figure 1 使用维护的流程图几何；Figures 2-9 只读取新生成的标准指标和 Parquet
probes。缺少 seed、列或必需实验单元时，绘图会直接失败。

### 验证

```powershell
python -m ruff format --check .
python -m ruff check .
python -m mypy src
python -m pytest -m "not gpu" -q
python -m sfor_cl.cli reproduce experiment=paper/all --verify-only
python -m build
```

“仓库与协议覆盖完整”和“论文数值已完整复现”是不同结论。非 GPU 测试验证代码
结构、公式、不变量、绘图和 dry-run 覆盖；只有实际跑完声明的 GPU 网格后，才能
报告数值复现。详见[复现协议](docs/reproduction.md)。

## English

This is a clean-room, configuration-driven reproduction of **On the
Instability of Orthogonal LoRA in Continual Learning**. SeqFT, EWC, Base SVD,
O-LoRA, SFOR, Mature SFOR, and SD-LoRA share one continual-training engine.
Historical scripts, CSV files, figures, and results are not runtime inputs.

### Scope

- Five-task and fifteen-task classification sequences
- The heterogeneous TRACE sequence
- Paper seeds 42, 2026, and 38
- Named recipes for Tables 1-19 and Figures 1-9
- Sample-level classification accuracy and task-specific TRACE metrics
- SFOR gradient projection/WRP and Mature-SFOR adaptive projection/bounded SOBE
- Run manifests, asset locks, raw predictions, score matrices, Parquet probes,
  checksums, three-seed aggregation, PDF/PNG figures, and CSV/LaTeX tables

### Install

Full experiments require Python 3.10 or newer and a CUDA-enabled PyTorch
environment. Paper configurations use 4-bit quantization by default.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,quantization]"
```

Training never downloads models or datasets implicitly. Prepare and verify
assets explicitly:

```powershell
$env:HF_TOKEN = "your-hugging-face-token"
python model/download.py llama2_7b_hf
python model/verify.py llama2_7b_hf
python data/download.py ag_news --train-samples 2000 --test-samples 500
python data/verify.py ag_news
```

LLaMA-2 requires prior acceptance of Meta's license. Public Qwen snapshots
normally do not require a token. See [model assets](model/README.md) and
[dataset assets](data/README.md).

### Inspect Before Running

Resolve one experiment without loading Torch:

```powershell
python -m sfor_cl.cli run model=qwen2_5_3b_instruct method=mature_sfor benchmark=trace seed=2026 --dry-run
```

Audit the complete paper grid:

```powershell
python -m sfor_cl.cli reproduce experiment=paper/all --verify-only
python -m sfor_cl.cli reproduce experiment=paper/all --dry-run > run_plan.json
```

The registry expands the paper axes into 364 auditable cells. Remove
`--dry-run` to execute a prepared cell. Real runs write to `runs/<run_id>/`
and reject resumes with incompatible configurations or asset locks.

### Plotting

Figures are programs, not copied historical images or coordinates:

```powershell
python plotting/plot.py 2 --runs runs --output reports/figures
```

Figure 1 uses maintained diagram geometry. Figures 2-9 consume only newly
generated standardized metrics and Parquet probes. Missing seeds, columns, or
required cells are hard errors.

### Verification

```powershell
python -m ruff format --check .
python -m ruff check .
python -m mypy src
python -m pytest -m "not gpu" -q
python -m sfor_cl.cli reproduce experiment=paper/all --verify-only
python -m build
```

Repository/protocol coverage and numerical reproduction are different claims.
The non-GPU suite validates structure, formulas, invariants, plotting, and
dry-run coverage. Numerical reproduction can only be reported after executing
the declared GPU grid. See the [reproduction protocol](docs/reproduction.md).
