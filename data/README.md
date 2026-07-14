# Dataset Assets

Training never downloads a dataset implicitly. Prepare and verify each task
before a run, for example:

```powershell
python data/download.py ag_news --train-samples 2000 --test-samples 500
python data/verify.py ag_news
```

`data/lock.json` records source fingerprints, selected source indices, row
counts, the fixed split seed 42, and formatter version. TRACE uses 2,000 train
and 250 test examples; the classification suites use 2,000 and 500.
