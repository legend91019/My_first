# 历史实现审计 / Historical Implementation Audit

## 中文说明

历史目录只用于恢复研究意图，不是新仓库依赖，也没有被修改。

### 发现的问题

- 实验脚本包含硬编码本地路径和复制的 trainer/model 源码，而不是可组合配置。
- 两个历史目录有大量重复内容，修复通常只应用在其中一个副本。
- `ours_mature/trainer_ours.py` 在扩秩后冻结全部 B 列，包括新列，导致当前任务
  无法按预期训练新 B。
- `ours_mature_new/trainer_ours.py` 会屏蔽历史 B 梯度并允许新 B 训练；这与本仓库
  使用的论文语义一致。
- `ours_mature/run_experiment0.sh` 向旧 trainer 传入其不接受的 `--max_k` 与
  `--grad_acc` 参数。
- 新版 scheduler 使用原始 batch 数计算长度，而不是梯度累积后的 optimizer step。
- Base-SVD 版本对 projector 应使用当前任务还是历史任务特征存在分歧；本仓库固定
  使用历史任务特征。
- 历史分类 evaluator 计算 token accuracy；论文协议要求每样本解析一个标签并计算
  样本级准确率。
- 模型 revision、数据 revision/fingerprint、选择行号、包版本和运行校验和没有被
  一致记录。
- Mature SFOR shell 参数与实现快照的 rank growth 不一致。本仓库采用论文定义：
  初始 rank 8、上限 13、模型专属请求增量，并分别记录 requested/actual growth。
  上限为 13 不代表每个配置最终都必须到达 13。

### 净室解决方式

重写后的仓库集中管理生命周期，为每种方法提供经过测试的策略契约，锁定外部
资产，记录解析后的配置与环境溯源，使用论文官方指标，并且只从标准化新运行生成
报告。运行时不接受历史 checkpoint、CSV、图片或绝对路径。

## English

The historical directories were used only to recover research intent. They
are not dependencies of this repository and were not modified.

### Findings

- Experiment scripts contain hard-coded local paths and copied trainer/model
  sources instead of composable configuration.
- Large portions of the two historical directories are duplicated, with fixes
  commonly applied to only one copy.
- `ours_mature/trainer_ours.py` freezes every B column after expansion,
  including new columns, preventing intended current-task B learning.
- `ours_mature_new/trainer_ours.py` masks historical B gradients and allows new
  B columns to train; this matches the paper semantics used here.
- `ours_mature/run_experiment0.sh` passes `--max_k` and `--grad_acc` to an
  older trainer that does not accept them.
- A newer scheduler derives its length from raw batches instead of optimizer
  steps after gradient accumulation.
- Base-SVD variants disagree on whether current or historical task features
  define the projector. This repository fixes the source to historical tasks.
- A historical classification evaluator computes token accuracy. The paper
  protocol requires one parsed label and sample-level accuracy.
- Model revisions, dataset revisions/fingerprints, selected indices, package
  versions, and run checksums were not consistently recorded.
- Mature-SFOR shell parameters and implementation snapshots disagree about
  rank growth. This repository follows the paper: initial rank 8, cap 13,
  model-specific requested increments, and separate requested/actual growth.
  A cap of 13 does not mean every configuration must finish at 13.

### Clean-Room Resolution

The rewrite centralizes lifecycle logic, provides a tested strategy contract
for every method, locks external assets, records resolved configuration and
environment provenance, uses official paper metrics, and regenerates reports
only from standardized new runs. Historical checkpoints, CSV files, figures,
and absolute paths are not accepted by the runtime.

