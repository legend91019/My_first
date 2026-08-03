# Remote Runbook / 远程运行手册

## 中文

GPU 可用性必须在每批启动前用 `nvidia-smi` 重新检查，文档不记录容易过期的
空闲卡号。不得终止其他用户进程；每张 GPU 同时最多运行一个训练 cell。

正式远端目录必须来自 committed-source archive，并保留 `data`、`model`、
`runs`、`logs` 和 `failed_runs`。每次 `--execute` 会读取
`DEPLOYMENT.json`，重新计算 tracked-file manifest，并逐文件核对 size 和
SHA-256；任一文件缺失或变化都会在首个 cell 前阻塞。

先 dry-run：

```bash
cd /home/znsoft/my_first_formal_repo_faithful_v1
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src \
  /home/znsoft/office/office_env/bin/python scripts/run_revision_slice.py \
  --recipe main --model qwen3_4b_base \
  --benchmark official_cl_benchmark_v3 \
  --order order_1 --seed 42 \
  --selection-lock reports/validation_selection.json \
  --deployment-record DEPLOYMENT.json
```

只有 validation lock、单方法门禁和 GPU 检查全部通过，并得到用户确认后，才在
同一命令增加 `--execute`。不要用 `tail -f` 持续监控；记录预计完成时间，
间隔检查日志和进程即可。

## English

Recheck GPU ownership before every batch; static idle-GPU claims do not belong
in the runbook. Never terminate another user's process and run at most one
training cell per GPU.

Formal execution uses the committed-source deployment, preserves all runtime
asset roots, verifies every tracked file against `DEPLOYMENT.json`, and
requires the schema-3 validation lock. The command above is intentionally a
dry-run. Add `--execute` only after validation, one-cell method gates, GPU
inspection, and explicit approval. Prefer estimated completion times and
periodic checks over continuous log monitoring.
