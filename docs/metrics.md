# 评估指标 / Evaluation Metrics

## 中文说明

每个阶段评估所有已学任务，并写入方阵 `R`；`R[i,j]` 表示学习任务 `i` 后在任务
`j` 上的主指标。未来任务单元格为空，绝不填零。

| 任务 | 主指标 | 解析契约 |
| --- | --- | --- |
| 分类序列与 TRACE AG News | 样本级准确率 | 每个样本解析为一个规范类别标签 |
| GSM8K | 数值精确匹配 | 最后一个规范化有符号十进制数，忽略千位逗号 |
| ScienceQA | 选项准确率 | 唯一且无歧义的 A-E 选项 |
| DialogSum | ROUGE-L F1 | 词级最长公共子序列 |
| CodeAlpaca | ROUGE-L F1 | 与 DialogSum 相同的固定规范化规则 |

分类指标明确不是 token accuracy。仓库保存全部原始预测与 reference，并记录解析
失败数。学习 `T` 个任务后计算：

```text
AA  = mean_j R[T,j]
BWT = mean_{j<T} (R[T,j] - R[j,j])
FM  = mean_{j<T} (max_{i in [j,T-1]} R[i,j] - R[T,j])
```

Representation Drift Similarity 使用固定 Task-1 测试样本，提取最后一层最后一个
非 padding token，并计算 Task-1 阶段与最终阶段特征的成对平均余弦相似度。

## English

Every stage evaluates all learned tasks and writes a square matrix `R`, where
`R[i,j]` is task `j`'s primary score after learning task `i`. Future-task
cells are empty and never zero-filled.

| Task | Primary metric | Parsing contract |
| --- | --- | --- |
| Classification suites and TRACE AG News | sample accuracy | one canonical class label per example |
| GSM8K | numeric exact match | final normalized signed decimal, ignoring commas |
| ScienceQA | option accuracy | one unambiguous A-E option |
| DialogSum | ROUGE-L F1 | word-token longest common subsequence |
| CodeAlpaca | ROUGE-L F1 | the same pinned normalization as DialogSum |

Classification is explicitly not token accuracy. All raw predictions and
references are retained, and parse failures are counted. For `T` learned
tasks, the repository computes:

```text
AA  = mean_j R[T,j]
BWT = mean_{j<T} (R[T,j] - R[j,j])
FM  = mean_{j<T} (max_{i in [j,T-1]} R[i,j] - R[T,j])
```

Representation Drift Similarity uses fixed Task-1 test examples, the final
non-padding token in the final transformer layer, and mean paired cosine
similarity between Task-1-stage and final-stage features.
