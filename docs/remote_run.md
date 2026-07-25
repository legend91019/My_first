# Remote Runbook / 远程运行手册

## 中文

当前远程检查结果（2026-07-24 16:55）：GPU 0 和 GPU 1 空闲，GPU 2/3
各有一个正在运行的 `qat_main.py` 进程，不能占用。根分区约剩 2.6 TB。

代码通过 GitHub 版本库同步。首次运行使用 clone，之后更新只需 `git pull`：

```bash
git clone https://github.com/legend91019/My_first.git ~/my_first_formal_repo
cd ~/my_first_formal_repo
/home/znsoft/office/office_env/bin/python -m pip install -e . --no-deps
/home/znsoft/office/office_env/bin/python model/download.py qwen3_4b_base
for d in dbpedia_14 amazon_polarity yahoo_answers_topics ag_news; do
  /home/znsoft/office/office_env/bin/python data/download.py "$d"
done
mkdir -p logs
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src nohup /home/znsoft/office/office_env/bin/python \
  scripts/run_revision_slice.py --recipe main --model qwen3_4b_base \
  --benchmark standard_cl_4 --order order_1 --seed 42 --execute \
  > logs/main-order1-seed42.log 2>&1 &
```

启动前再次执行 `nvidia-smi`，确认 GPU 0 仍只有 Xorg 的少量显存。监控命令：

```bash
tail -f logs/main-order1-seed42.log
nvidia-smi -i 0
```

该 slice 包含 Qwen3-4B、标准四任务 Order 1、seed 42 的十种主表方法。runner 为
每个 cell 写独立日志，跳过 complete manifest，并在首个失败处停止。主表使用
`main_outcomes`，不运行机制 probe；机制指标由 `revision/mechanism` 独立生成。

## English

At the read-only inspection on 2026-07-24 16:55, GPUs 0 and 1 were idle.
GPUs 2 and 3 each ran a `qat_main.py` process and must not be touched. About
2.6 TB remained on the root filesystem.

Source is synchronized through GitHub. The first slice contains all ten
Qwen3-4B, Order-1, seed-42 main methods. It writes one log per cell, skips
complete manifests, and stops on the first failure. Main-table cells use
`main_outcomes`; strict diagnostics are produced separately by
`revision/mechanism`.
