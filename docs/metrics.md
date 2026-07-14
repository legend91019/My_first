# Evaluation Metrics

Every stage evaluates all tasks learned so far and writes a square score matrix
`R`, where `R[i,j]` is task `j`'s primary score after learning task `i`.
Future-task cells are empty, never zero-filled.

| Task | Primary metric | Parsing contract |
| --- | --- | --- |
| Classification suites and TRACE AG News | sample accuracy | one generated canonical class label per example |
| GSM8K | numeric exact match | final normalized signed decimal, ignoring commas |
| ScienceQA | option accuracy | one unambiguous A-E option |
| DialogSum | ROUGE-L F1 | word-token longest common subsequence |
| CodeAlpaca | ROUGE-L F1 | same pinned normalization as DialogSum |

Classification is deliberately not token accuracy. Every raw prediction and
reference is retained, and parse failures are counted in the metric record.

For `T` learned tasks, the repository computes:

```text
AA  = mean_j R[T,j]
BWT = mean_{j<T} (R[T,j] - R[j,j])
FM  = mean_{j<T} (max_{i in [j,T-1]} R[i,j] - R[T,j])
```

Representation Drift Similarity uses fixed Task-1 test examples, the final
non-padding token in the last transformer layer, and mean paired cosine
similarity between Task-1 and final-stage features.
