# Standard Main Protocol / 标准主实验协议

## 中文

标准比较表使用四个文本分类任务，而不是旧稿的 `classification_5`：

| Order | 任务序列 |
| --- | --- |
| 1 | DBpedia -> Amazon -> Yahoo -> AG News |
| 2 | DBpedia -> Amazon -> AG News -> Yahoo |
| 3 | Yahoo -> Amazon -> AG News -> DBpedia |

仓库中的实际数据集标识分别为 `dbpedia_14`、`amazon_polarity`、
`yahoo_answers_topics` 和 `ag_news`。每个任务固定选择 2,000 个训练样本和
500 个测试样本，数据划分 seed 为 42；模型随机 seed 为 42、2026、38。

完整主表包含 14 种方法、Qwen3-4B/8B、三种 order 和三种 seed，共 252 个 cell；
每个模型各 126 个。方法依次为 SeqLoRA、Replay-5%、LwF、EWC、Projected LoRA、
O-LoRA、N-LoRA、SD-LoRA、InfLoRA、CL-LoRA、GORP、SFOR、O-LoRA + BSR 和
SD-LoRA + BSR。SD-LoRA、InfLoRA 和 CL-LoRA 明确标为 causal-LM adaptation。

所有方法使用 rank 8、alpha 16、dropout 0.05、Q/V target、1 epoch、有效 batch 8，
并在每个任务重新创建相同 AdamW 与 scheduler。Replay-5% 替换 5% 训练位置而不增加
optimizer step。GORP 仅保留论文规定的 Adam 一阶矩与 full Q/V 投影例外。
`classification_5` 与 TRACE 保留为独立实验，不得与标准表合并。

## English

The standard comparison uses four classification tasks rather than the old
`classification_5` benchmark. Orders 1-3 are listed in the table above and
map to the dataset identifiers `dbpedia_14`, `amazon_polarity`,
`yahoo_answers_topics`, and `ag_news`.

Each task uses a deterministic 2,000/500 train/test selection with split seed
42. Model seeds are 42, 2026, and 38. The corrected grid has 14 methods across
Qwen3-4B/8B, three task orders, and three seeds: 252 main-table cells, or 126
per model. SD-LoRA, InfLoRA, and CL-LoRA are labeled causal-LM adaptations.

All rows share rank 8, alpha 16, dropout 0.05, Q/V targets, one epoch, effective
batch size 8, task-local AdamW, and a task-local scheduler. Replay-5% replaces
positions without adding optimizer steps. GORP's declared Adam-first-moment and
full-Q/V projection is the sole optimizer exception. `classification_5` and
TRACE remain separate practical benchmarks.

Ten methods with method-specific hyperparameters are selected from four
predeclared candidates on deterministic 10% training holdouts. SeqLoRA,
Replay-5%, Projected LoRA, and SD-LoRA use fixed official/protocol values. A
generated selection lock records the candidate, validation config hash, and
shared split hash for every main-table run; test metrics cannot enter selection.

Resource reporting separates training and evaluation wall time and derives
GPU-hours from measured elapsed time and the actual visible GPU count. Each
manifest also records GPU model and memory, precision, optimizer steps,
training examples, trainable and stored parameters, peak allocated/reserved
memory, auxiliary forwards, Fisher examples, and method-specific SVD costs.
