# 复现协议 / Reproduction Protocol

## 中文说明

### 状态分级

| 级别 | 含义 | 当前仓库证据 |
| --- | --- | --- |
| 覆盖完整 | 每个编号论文产物都有声明的实验单元 | 由 `paper/all --verify-only` 验证 |
| 功能复现 | 每个单元均执行完成并产生合法产物 | 需要在目标 GPU 环境实际执行 |
| 数值复现 | 三种子聚合满足容差并保留论文定性结论 | 需要完整标准化运行结果 |

只验证了较低级别时，不得报告更高级别结论。

### 固定协议

- 训练种子：42、2026、38
- 数据切分种子：42
- 分类任务预算：每任务 2,000 train / 500 test
- TRACE 预算：每任务 2,000 train / 250 test
- LoRA：rank 8、alpha 16、dropout 0.05、q_proj/v_proj、无 bias
- AdamW：学习率 1e-4、betas (0.9, 0.999)、epsilon 1e-8、weight decay 0
- 有效 batch size：8
- scheduler 长度：梯度累积后的 optimizer step 数
- Mature SFOR rank 上限：13
- 论文模型配置默认使用 4-bit 量化

LLaMA-2-7B 使用 tau 0.93、k_min 4、max_k 20、增长步长 1；
Qwen2.5-3B 使用 tau 0.95、k_min 4、max_k 32、增长步长 2。
五任务轨迹示例分别为 `8,9,10,11,12` 与 `8,10,12,13,13`。13 是上限，
不是两个配置必须共同达到的终值。

### 工作流

1. 创建并记录 Python/CUDA 环境。
2. 用 `model/download.py` 下载模型；commit hash 与文件校验和写入本地锁。
3. 用 `data/download.py` 准备数据；记录 fingerprint、原始行号、行数、切分种子
   和 formatter 版本。
4. 执行 `paper/all --dry-run` 并调度生成的命令。
5. 仅当配置与资产锁 hash 完全一致时恢复运行。
6. 每阶段评估所有已学任务，并保存原始预测。
7. 聚合三组种子前先验证预期 cell-id。
8. 只从新 run tree 生成 CSV/LaTeX 表格和 PDF/PNG 图片。

### 硬件与存储

实际需求取决于精度、checkpoint 策略和 device map。1.5B/3B/7B 实验需要数十
GB 量级空间；32B 以及 364 个单元产生的 adapter、probe 和原始生成结果需要更多。
32B 通常需要多张高显存 GPU 或单独验证的量化配置。不同量化协议必须分开报告，
不能静默混入同一聚合结果。

### 本地已验证内容

本地验收覆盖配置校验、364 单元论文网格、资产损坏检测、确定性数据选择、
projector/WRP/SOBE 不变量、rank 轨迹、baseline 注册、optimizer hook 顺序、
指标、运行溯源、严格聚合，以及基于合成标准数据实际渲染 Figures 1-9 的 PDF/PNG。

大模型训练、CUDA 混合精度、完整 GPU 网格和数值对照属于硬件延后验证项。失败或
未执行单元必须报告为缺失，不能用论文数字或旧 CSV 代替。

## English

### Status Levels

| Level | Meaning | Current repository evidence |
| --- | --- | --- |
| Coverage complete | Every numbered artifact has declared run cells | Verified by `paper/all --verify-only` |
| Functionally reproduced | Every cell finishes and produces valid artifacts | Requires execution on the target GPU environment |
| Numerically reproduced | Three-seed aggregates meet tolerances and preserve qualitative conclusions | Requires completed standardized runs |

Do not report a stronger level when only a weaker one has been verified.

### Fixed Protocol

- Training seeds: 42, 2026, 38
- Dataset split seed: 42
- Classification budget: 2,000 train / 500 test per task
- TRACE budget: 2,000 train / 250 test per task
- LoRA: rank 8, alpha 16, dropout 0.05, q_proj/v_proj, no bias
- AdamW: learning rate 1e-4, betas (0.9, 0.999), epsilon 1e-8,
  weight decay 0
- Effective batch size: 8
- Scheduler length: optimizer steps after gradient accumulation
- Mature-SFOR rank cap: 13
- Paper model configurations use 4-bit quantization by default

LLaMA-2-7B uses tau 0.93, k_min 4, max_k 20, and growth step 1.
Qwen2.5-3B uses tau 0.95, k_min 4, max_k 32, and growth step 2.
Example five-task trajectories are `8,9,10,11,12` and `8,10,12,13,13`.
Thirteen is a cap, not a required common final rank.

### Workflow

1. Create and record the Python/CUDA environment.
2. Download models with `model/download.py`; commit hashes and file checksums
   are frozen in the local lock.
3. Prepare datasets with `data/download.py`; record fingerprints, source row
   indices, row counts, split seed, and formatter version.
4. Run `paper/all --dry-run` and schedule the emitted commands.
5. Resume only when configuration and asset-lock hashes match exactly.
6. Evaluate every stage on every learned task and retain raw predictions.
7. Verify expected cell IDs before aggregating the three seeds.
8. Generate CSV/LaTeX tables and PDF/PNG figures only from the new run tree.

### Hardware and Storage

Requirements depend on precision, checkpoint policy, and device map. Plan for
tens of gigabytes for 1.5B/3B/7B experiments and substantially more for 32B,
plus adapters, probes, and raw generations from 364 cells. The 32B recipe
normally needs multiple high-memory GPUs or a separately validated quantized
configuration. Different quantization protocols must be reported separately.

### Verified Locally

Local acceptance covers configuration validation, the 364-cell paper grid,
asset corruption detection, deterministic data selection, projector/WRP/SOBE
invariants, rank trajectories, baseline registration, optimizer hook order,
metrics, provenance, strict aggregation, and actual PDF/PNG rendering of
Figures 1-9 from synthetic standardized rows.

Large-model training, CUDA mixed precision, the complete GPU grid, and
numerical comparison are hardware-deferred. Failed or unexecuted cells remain
missing and are never replaced by paper numbers or historical CSV values.

