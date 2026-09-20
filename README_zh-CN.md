# Orthogonal LoRA 在持续学习中的不稳定性

这是顶层中文说明。英文规范入口见 [README.md](README.md)；两个版本描述同一套
复现契约。

## 中文说明

本仓库是当前论文草稿的匿名复现代码。目标是让审稿人或研究者从环境安装、数据
准备、轻量校验、GPU 实验启动，到本地输出审计和论文表格/图形汇总，都
能按 README 完整复现。仓库不提交 checkpoint、预测文件、模型权重、受限数据、
token、SSH 信息或本机绝对路径。

## English

For the English entry point, see [README.md](README.md).

## 论文范围

代码约定为 `Delta W = s B A`：`A` 是先作用于输入的路由/降维因子，`B` 是输出
侧因子。

核心诊断是 **双线性优化偏离**（Bilinear Optimization Divergence, BOD），用于
度量相对 task-start anchor 的历史方向 effective-update response。共享 adapter
干预是 **半冻结正交路由**（Semi-Frozen Orthogonal Routing, SFOR）：Task 1 后
冻结共享 `B`，对当前 `A` 梯度做投影，并在 optimizer step 后执行 WRP。累计
O-LoRA 的 **hard protection** 包含 function-preserving 初始化 retraction、当前
block 的 `A` 梯度投影、post-step WRP；历史 block 不更新。

当前论文需要复现的范围是：

- Qwen3-8B Standard CL 四任务，`order_1/order_2/order_3`，seeds
  `38/42/2026`。
- 主表报告的方法：Seq-LoRA、Replay、EWC、LwF、Projected-LoRA、SFOR、
  O-LoRA、O-LoRA hard protection、IncLoRA、SD-LoRA、N-LoRA。
- Projected-LoRA/SFOR 组件实验。
- O-LoRA nested hard-protection 消融：retraction only、retraction + `A`
  gradient projection、完整 hard protection。
- effective-update regularization 与完整 BSR 只作为诊断/机制对照，不包装为主
  方法。
- DBpedia -> Amazon 机制追踪，包含 `D_eff`、`D_old`、`rho_BOD`、KL、WRP
  violation。
- 当前论文保留的 zero-shot MMLU/general-capability 实验。
- 已批准的跨 backbone 检查：unquantized BF16
  `mistralai/Mistral-7B-v0.3`，Order-1、五个核心方法、seeds
  `38, 42, 2026`，共 15 个 cell。

rank/scaling、15-task、InfLoRA 等路径若存在，只能视为 optional/experimental
或历史代码；除非论文实际报告结果，否则不得声称已复现。论文公开代码面的唯一
规范清单是 `configs/reproduction/paper_release.yaml`。

## 仓库结构

- `src/sfor_cl/`：配置、方法、训练、评估、probe、runtime recipe、报告生成。
- `configs/experiment/revision/`：当前 revision cohort 的冻结 YAML 契约。
- `scripts/`：准备、训练 slice、评估、审计、绘图脚本。
- `tests/`：unit、integration、smoke、golden 测试。
- `docs/`：协议、指标、方法、历史审计和 runbook。
- `model/`、`data/`：模型/数据下载与校验说明。
- `plotting/`：图形生成入口。

大型 artifact 必须放在 Git 外部。不要提交模型权重、checkpoint、预测文件、下载
数据、远端结果压缩包或私有部署记录。

## 安装

真实 Qwen3-8B 训练建议使用 Linux + CUDA。Windows 可用于文档检查、dry-run、
bundle 审计和多数单测。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e ".[dev]"
```

PowerShell：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
python -m pip install -e ".[dev]"
```

Qwen3 等 gated Hugging Face 模型需要在仓库外登录。真实 Hugging Face token
只能放在 shell、credential store 或安全环境变量中，不要写入代码、YAML、日志、
README 或 issue。

```bash
huggingface-cli login
export HF_HOME=/path/to/hf-cache
```

## 数据准备

训练不会隐式下载资产。只准备和校验需要运行的模型与 benchmark。

```bash
python model/download.py qwen3_8b_base
python model/verify.py qwen3_8b_base
python model/download.py mistral_7b_base
python model/verify.py mistral_7b_base
python scripts/import_official_cl_benchmark.py --output data/official_cl_benchmark_v1
python scripts/verify_official_cl_benchmark.py --root data/official_cl_benchmark_v1
```

更多 asset lock 与 checksum 说明见 [model/README.md](model/README.md) 和
[data/README.md](data/README.md)。

## 快速开始

先运行轻量校验：

```bash
PYTHONPATH=src python scripts/verify_paper_release.py \
  --manifest configs/reproduction/paper_release.yaml
PYTHONPATH=src python -m sfor_cl.cli reproduce experiment=paper/all --verify-only
PYTHONPATH=src python scripts/run_revision_slice.py --recipe main --model qwen3_8b_base --method sfor --order order_1 --seed 42
PYTHONPATH=src python scripts/run_olora_hard_protection_v1.py --phase bridge
PYTHONPATH=src python scripts/run_sfor_family_trace_v1.py --method sfor --seed 42
```

第一条命令展开并审计当前论文的全部 recipe，不加载 Torch、模型或数据；第二条
校验保留的历史 `paper/*` 映射。训练命令默认 dry-run；只有显式加 `--execute`
才启动训练。

## 完整实验网格

正式 GPU cell 需要先核对部署身份与 asset lock：

```bash
PYTHONPATH=src python scripts/run_revision_slice.py \
  --recipe main \
  --model qwen3_8b_base \
  --benchmark official_cl_benchmark_v3 \
  --method projected_lora \
  --order order_1 \
  --seed 42 \
  --selection-lock reports/validation_selection.json \
  --deployment-record DEPLOYMENT.json \
  --execute
```

主表复现时，对报告的方法集合、三个 order、seeds `38, 42, 2026` 重复该命令。
validation selection lock 与 deployment record 在本地生成并由 Git 忽略。启动前
可先 dry-run 某个方法 slice：

```bash
PYTHONPATH=src python scripts/run_revision_slice.py --recipe main --model qwen3_8b_base --method olora --order order_2
```

Projected-LoRA/SFOR 组件与机制追踪：

```bash
PYTHONPATH=src python scripts/run_projected_ablation_v1.py
PYTHONPATH=src python scripts/run_sfor_family_trace_v1.py
```

O-LoRA 组件、nested hard-protection 与诊断 BSR：

```bash
PYTHONPATH=src python scripts/run_olora_ablation_v2.py
PYTHONPATH=src python scripts/run_olora_hard_protection_v1.py --phase formal
PYTHONPATH=src python scripts/run_revision_slice.py --recipe olora_component_ablation_v1
```

MMLU/general-capability：

```bash
PYTHONPATH=src python scripts/run_mmlu_general_ability_v1.py --help
```

独立的 O-LoRA hard-protection MMLU 扩展沿用 Order-1 和三个 seed，结果写入可断点
续跑的本地目录；公开参数不包含机器专用路径：

```bash
PYTHONPATH=src python scripts/run_mmlu_hard_protection_v1.py \
  --runs-root /path/to/final-adapter-runs \
  --model-root model/weights/qwen3_8b_base \
  --mmlu-root /path/to/mmlu \
  --output-root runs/mmlu_hard_protection \
  --dry-run
```

第二模型对比使用公开的 `mistralai/Mistral-7B-v0.3` Base，别名为
`mistral_7b_base`。冻结协议为 `quantization: none`、BF16、
`official_cl_benchmark_v3`、五个核心方法、Order-1、seeds `38, 42, 2026`。
除模型身份、架构和 tokenizer 外，其余设置与 Qwen3-8B 主实验一致。启动前先检查
15 个命令：

```bash
PYTHONPATH=src python scripts/run_revision_slice.py \
  --recipe second_backbone_order1_v2 \
  --model mistral_7b_base
```

## 本地输出与审计

本仓库只发布代码、配置、测试和文档，不附带论文结果、预测、checkpoint、日志或
下载数据。本地运行应保留审计所需的 manifest、resolved config、summary、task
matrix、checksums 与 probe 文件，但这些内容不能进入 Git。

O-LoRA hard-protection 审计：

```bash
PYTHONPATH=src python scripts/audit_experiment_bundle.py \
  --runs-root /path/to/sfor_runs/olora_hard_protection_v1_20260907 \
  --recipe olora_hard_protection_v1 \
  --cell-manifest /path/to/sfor_logs/olora_hard_protection_v1_20260907/cells.json \
  --output olora_hard_protection_audit.json
```

2026-09-07 completion audit 会验证 Order-2/Order-3 hard-protection completion
cells 以及匹配的 Order-1 nested controls。论文的三 order O-LoRA hard-protection
聚合还依赖更早的 Order-1 hard-protection cohort。除非两部分来源的原始
`summary.json` 和 `task_score_matrix.csv` 都存在并一起通过审计，否则不要从本仓库
引用九 run 聚合数值。

机制图：

```bash
PYTHONPATH=src python scripts/plot_mechanism_family.py \
  --family sfor \
  --raw-root /path/to/sfor_family/raw \
  --layers-root /path/to/sfor_family/layers \
  --output-root outputs/sfor_family
```

表格/报告：

```bash
PYTHONPATH=src python scripts/report.py --help
PYTHONPATH=src python scripts/audit_faithful_cell.py --help
```

## 指标定义

- `AA`：最后 checkpoint 对所有已学任务的平均准确率。
- `LA`：每个任务刚学习完成时的 immediate learning accuracy。
- `BWT`：旧任务 final-minus-acquisition 的平均变化，越接近零表示遗忘越少。
- `FM`：signed forgetting，平均
  `max_{t in {i,...,N-1}} a_{t,i} - a_{N,i}`；正向迁移时可为负。
- `D_eff`：相对 task anchor 的 effective-update drift。
- `D_old`：历史子空间 response。
- `rho_BOD`：`D_old / (D_eff + eps)`，论文中以百分比报告。
- `WRP violation`：post-step projection 前/后的保护子空间 residual。

论文均值使用声明的 seed 集合；`n=3` 时样本标准差使用 `ddof=1`。

## 预期输出

完整 run 目录应包含：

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

机制追踪还应包含 `probes/task2_steps.parquet`、`probes/layers.parquet` 和
`probes/probe_manifest.json`。

## 故障排查

- CUDA OOM：先减少并发；不要为论文 cell 改 rank、alpha、target、order、seed
  或训练长度。
- Qwen3 access denied：确认 Hugging Face 权限和仓库外缓存位置。
- 审计显示 missing cells：重新运行或恢复本地 cell；不要用论文数字填补缺失行。
- aggregate identity mismatch：检查 `DEPLOYMENT.json`、model/data locks、
  selection lock 与 `resolved_config.yaml`。
- MMLU 差异：论文使用 Order-1 最终 checkpoint，zero-shot 评估，不在 MMLU 上
  训练或调参。

## 发布与隐私

不要提交 `.env`、Hugging Face token、SSH host、私钥、远端机器名、本机用户名绝
对路径、下载数据、模型权重、checkpoint、预测 dump、`training_state.pt` 或结果
压缩包。文档和 issue 中只使用 `/path/to/...` 这类占位路径。

发布前必须运行测试、dry-run、本地输出审计、`git diff --check` 和
`scripts/package_committed_source.py`；打包器会拒绝被跟踪的结果、下载资产、
credential 与私有机器路径。

## 引用与许可

代码使用 MIT License。引用元数据见 [CITATION.cff](CITATION.cff)。匿名评审期
间请引用论文标题，不暴露作者身份。
