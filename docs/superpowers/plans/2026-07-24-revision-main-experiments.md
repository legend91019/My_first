# Revision Main Experiments / 大修主实验实施计划

This change prepares the Qwen3 revision experiments; numerical reproduction is
claimed only after remote runs complete.

本次改动只准备 Qwen3 大修实验代码；远程实验完成前不宣称已经数值复现。

1. Add the four-task standard protocol used by recent orthogonal-LoRA work:
   `dbpedia_14 -> amazon_polarity -> yahoo_answers_topics -> ag_news`, plus
   Orders 2 and 3 from the published order table.
2. Keep `classification_5` and `trace` as separate practical benchmarks.
3. Use Qwen3 dense models, seeds `42, 2026, 38`, identical data/prompt/LoRA
   settings, and a locked tuning budget.
4. Main executable baselines are sequential LoRA, incremental LoRA, O-LoRA,
   projected LoRA, Replay, LwF, EWC, N-LoRA, SFOR, and Mature SFOR.
5. GORP and OLieRA remain explicit interface follow-ups: their original
   algorithms require full-rank gradient-space and multiplicative weight-update
   hooks, so an adapter-only approximation must not be presented as faithful.

先运行协议测试、完整测试、静态检查和 revision dry-run，再检查远程 GPU。只有确认某张
卡空闲且模型/数据锁匹配后才启动训练，并保留日志和断点以便中断恢复。
