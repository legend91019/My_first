# 数据资产 / Dataset Assets

## 中文说明

训练不会隐式下载数据集。每项任务都必须先准备并校验，例如：

```powershell
python data/download.py ag_news --train-samples 2000 --test-samples 500
python data/verify.py ag_news
```

论文的 `official_cl_benchmark_v3` 不使用上面的通用 2,000/500 预处理切片；它通过
`scripts/import_official_cl_benchmark.py` 导入 Standard CL 文件，并由
`scripts/verify_official_cl_benchmark.py` 校验。四任务训练量依次为 DBpedia
10,000、Amazon 5,000、Yahoo 10,000、AG News 4,000，每项测试 7,600。导入后的
JSON 与 `data/lock.json` 都是本地资产，受 `.gitignore` 保护，不进入源码发布。

`data/lock.json` 记录来源 fingerprint、被选中的原始行号、行数、固定切分种子
42 和 formatter 版本。TRACE 每项任务使用 2,000 个训练样本和 250 个测试样本；
分类序列使用 2,000/500。CodeAlpaca 只有训练集，因此会先用种子 42 做确定性、
互不重叠的训练/测试切分。GLUE 与 SuperGLUE 使用带标签的 validation split。

## English

Training never downloads datasets implicitly. Prepare and verify every task
before running it, for example:

```powershell
python data/download.py ag_news --train-samples 2000 --test-samples 500
python data/verify.py ag_news
```

The paper's `official_cl_benchmark_v3` does not use the generic 2,000/500
prepared slices above. Import the Standard CL files with
`scripts/import_official_cl_benchmark.py` and verify them with
`scripts/verify_official_cl_benchmark.py`. The four training sets contain
10,000 DBpedia, 5,000 Amazon, 10,000 Yahoo, and 4,000 AG News examples; every
test set contains 7,600 examples. Imported JSON files and `data/lock.json` are
local assets protected by `.gitignore`, not source-release content.

`data/lock.json` records source fingerprints, selected source indices, row
counts, fixed split seed 42, and formatter version. TRACE uses 2,000 training
and 250 test examples per task; classification sequences use 2,000/500.
CodeAlpaca has only a training split, so the repository first creates a
deterministic, disjoint train/test split with seed 42. GLUE and SuperGLUE use
labeled validation splits.
