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

完整主表是 Qwen3-4B/8B、三种 order、三种 seed 与十种可执行方法的笛卡尔积。
先运行 Qwen3-4B、Order 1、seed 42 进行接口和超参数筛查，筛查设置锁定后才扩展
到其他 order、seed 和 8B。`classification_5` 与 TRACE 保留为独立的实用性实验，
不得与标准表合并。

GORP 与 OLieRA 暂不伪装成普通 LoRA strategy：前者需要 Adam 一阶矩驱动的全参数
梯度子空间，后者需要乘法权重更新。只有在实现并测试相应优化器/模型权重 hook 后，
才能以论文方法名进入主表。

## English

The standard comparison uses four classification tasks rather than the old
`classification_5` benchmark. Orders 1-3 are listed in the table above and
map to the dataset identifiers `dbpedia_14`, `amazon_polarity`,
`yahoo_answers_topics`, and `ag_news`.

Each task uses a deterministic 2,000/500 train/test selection with split seed
42. Model seeds are 42, 2026, and 38. The full main grid crosses Qwen3-4B/8B,
three task orders, three seeds, and ten executable methods. Qwen3-4B Order 1
seed 42 is the screening slice; settings are locked before expanding to the
remaining orders, seeds, and Qwen3-8B.

`classification_5` and TRACE remain separate practical benchmarks. GORP and
OLieRA are not represented by renamed adapter-only approximations: their
published algorithms require optimizer/model hooks that must be implemented
and tested before those names can enter the main result table.
