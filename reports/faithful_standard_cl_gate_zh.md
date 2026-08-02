# SFOR 官方 Standard CL 阶段报告

更新时间：2026-08-02

## 当前结论

新的主实验协议为 `official_cl_benchmark_v2`，run/log namespace 为
`faithful_standard_cl_v2`。v2 复用完全相同的 v1 只读官方数据资产，资产
hash 为 `2479ca9a8868ac70167faa8317dd6742e99c5a51ddcfbf17dcf84e3c025e716b`；
协议变化仅限于评估时按 manifest Options 做 greedy 前缀约束。

官方 O-LoRA 代码使用自由生成，然后提取字符串并做 exact/ROUGE 评分，不能
保证输出属于 Options。v1 LwF 的 5 个非法输出由此产生，不是标签表、parser
或 test-reference 泄漏。v2 约束树只读取 `TaskConfig.labels` 和 EOS，不读取
reference。实际 Qwen3-4B tokenizer 的 33 条标签路径全部唯一、以 EOS 结束，
最长 5 tokens；真实单样本模型 anchor 输出合法标签 `Office Holder`。

验证状态：`220 passed, 1336 subtests passed`；ruff 全部通过；官方数据验证、
五方法 dry-run、共享协议一致性和真实模型单样本约束生成均通过。

2026-08-02 的新鲜验证使用远端训练环境，结果为 `220 passed in 10.48s`。
官方资产验证器复现了来源 commit
`07117e1fc4a5f5ad9308a815a42cee8f46502dc8` 和资产 hash
`2479ca9a8868ac70167faa8317dd6742e99c5a51ddcfbf17dcf84e3c025e716b`。
远端环境未安装 ruff；本地 linked worktree 在 commit `26131e1` 上执行
`uvx ruff check src tests` 通过。

## v2 Order-1 / seed-42 门禁结果

以下是单 cell 门禁结果，不是每个 order 的三 seed 聚合，也不是主表比较。
严格审计器从四阶段矩阵重新计算 AA/LA/BWT/FM，并将全部 2,000 条保存预测
与对应任务的 manifest Options 比对。

| 方法 | AA | LA | BWT | FM | 非法标签 | 训练 / cell 总 wall | 峰值 allocated / reserved |
|---|---:|---:|---:|---:|---:|---:|---:|
| seq_lora | 0.79750 | 0.81750 | -0.026667 | 0.026667 | 0/2000 | 2581.11 / 2878.69s | 59,973,825,024 / 69,807,898,624 |
| replay_5pct | 0.81125 | 0.81125 | 0.000000 | 0.000000 | 0/2000 | 2544.71 / 2844.72s | 59,973,825,024 / 69,805,801,472 |
| lwf | 0.79625 | 0.80125 | -0.006667 | 0.008333 | 0/2000 | 3373.48 / 3648.51s | 59,985,622,016 / 69,837,258,752 |
| ewc | 0.80375 | 0.81375 | -0.013333 | 0.013333 | 0/2000 | 3356.29 / 3658.04s | 59,973,825,024 / 69,860,327,424 |
| olora | 0.79125 | 0.80750 | -0.021667 | 0.021667 | 0/2000 | 2884.00 / 3174.09s | 60,138,975,744 / 70,042,779,648 |

```text
seq_lora
[0.990]
[0.990, 0.640]
[0.980, 0.620, 0.725]
[0.985, 0.585, 0.705, 0.915]

replay_5pct
[0.990]
[0.990, 0.630]
[0.985, 0.630, 0.715]
[0.995, 0.605, 0.735, 0.910]

lwf
[0.990]
[0.990, 0.610]
[0.990, 0.615, 0.710]
[0.990, 0.595, 0.705, 0.895]

ewc
[0.990]
[0.990, 0.640]
[0.990, 0.585, 0.715]
[0.990, 0.620, 0.695, 0.910]

olora
[0.990]
[0.990, 0.635]
[0.985, 0.570, 0.695]
[0.985, 0.590, 0.680, 0.910]
```

五个门禁 cell 均使用 `3625` optimizer steps 和 `29000` 个训练样本；
分阶段计数为 `1250/625/1250/500` 与 `10000/5000/10000/4000`。
每阶段历史参数均未变化，所有记录 loss 均为有限值。20 个阶段 checkpoint
也已逐一在 CPU 加载，所有模型/运行张量和 Adam moments 均有限。五个 cell
的共享模型/数据/trainer/evaluation/seed/协议签名完全一致，SHA-256 为
`b38da7e66e4c8aa776739c21fae6102f1b7e093ad678d29437dff2c5a413629d`。
Replay replacement 为
`0/250/500/200`；LwF teacher auxiliary forwards 为
`0/5000/10000/4000`；EWC Fisher 样本为 `100/100/100/100`。LwF 每阶段
总 loss 都等于 CE 加 weighted KL。单卡 A100 上，cell 总 wall（训练加生成
评估）是现有的 GPU 占用时间代理；runner 未采样 GPU active cycles，因此
本报告不虚构独立的硬件 GPU-time 计数。

O-LoRA 每个任务精确增加一个 rank-8 Q/V block；stored parameter 容量为
`2,949,120 -> 5,898,240 -> 8,847,360 -> 11,796,480`，72 个适配层均具有
1/2/3/4 个 block span。Stage 2/3/4 末端乘 lambda 后的 A 正交 penalty 分别
为 `0.286497`、`0.407755`、`0.492200`，全部有限。O-LoRA 在该门禁 cell
没有超过 Replay-5%（AA `0.79125` 对 `0.81125`）；未修改任何超参数来强求
有利排名。

## Fidelity verdict 汇总

| Verdict | 方法 |
|---|---|
| pass | `seq_lora`（协议对照）；`sfor`（冻结方法定义，实证门禁待跑） |
| adapted | `inc_lora`、`replay_5pct`、`lwf`、`ewc`、`projected_lora`、`olora`、`n_lora`、`sd_lora`、`inflora`、`cl_lora`、`gorp`、`mature_sfor`、`olora_bsr`、`sd_lora_bsr` |
| blocked / fail | 文档审计阶段无；实证放行仍按方法逐 cell 门禁 |

`inflora` 和 `cl_lora` 已明确标为视觉方法的 LLM adaptation。
`projected_lora` 是仅投影消融；Projected LoRA 加 BSR 即 `sfor`，不重复计数。
各方法差异和官方 commit 证据保留在 `reports/baseline_fidelity/<method>.md`。

当前声明环境不具备官方 O-LoRA 数值 reference anchor 条件：远端模型根目录只有
Qwen3-4B（7.6 GiB），而官方仓库针对 T5/LLaMA。把官方脚本移植到 Qwen 本身
就是 adaptation，不能称为“官方代码/官方模型”锚点。因此 v2 O-LoRA cell 只
验证实现行为和趋势，不能把 `adapted` verdict 升级为精确数值复现。

## v1 诊断结果（不得进入 v2 主表）

| 方法 | AA | LA | BWT | FM | 非法标签 | 训练 wall time | 峰值 allocated / reserved |
|---|---:|---:|---:|---:|---:|---:|---:|
| seq_lora | 0.80125 | 0.81625 | -0.02000 | 0.023333 | 0/2000 | 2586.09s | 59,973,825,024 / 69,807,898,624 |
| replay_5pct | 0.81375 | 0.81500 | -0.001667 | 0.003333 | 0/2000 | 2614.97s | 59,973,825,024 / 69,805,801,472 |
| lwf | 0.80000 | 0.80500 | -0.006667 | 0.006667 | 5/2000 | 3265.28s | 59,985,622,016 / 69,837,258,752 |

四阶段 task matrix：

```text
seq_lora
[0.990]
[0.990, 0.630]
[0.980, 0.640, 0.725]
[0.985, 0.610, 0.690, 0.920]

replay_5pct
[0.985]
[0.990, 0.630]
[0.990, 0.620, 0.725]
[0.995, 0.605, 0.735, 0.920]

lwf
[0.990]
[0.990, 0.635]
[0.990, 0.615, 0.710]
[0.990, 0.625, 0.700, 0.885]
```

三者 optimizer steps 均为 `1250/625/1250/500`，训练样本均为
`10000/5000/10000/4000`。Replay replacement 为 `0/250/500/200`；
LwF auxiliary forwards 为 `0/5000/10000/4000`。v1 manifest 仅记录 LwF CE，
v2 已增加每阶段 raw KL、weighted KL、总 loss 和 weighted-KL/CE 比值。

## 路径与放行状态

- v1 Seq：`/home/znsoft/my_first_formal_repo_faithful_v1/runs/faithful_standard_cl_v1/faithful_standard_cl_v1-s42-7b581871aa`
- v1 Replay：`/home/znsoft/my_first_formal_repo_faithful_v1/runs/faithful_standard_cl_v1/faithful_standard_cl_v1-s42-4c053f9d32`
- v1 LwF：`/home/znsoft/my_first_formal_repo_faithful_v1/runs/faithful_standard_cl_v1/faithful_standard_cl_v1-s42-b1dfcf53de`
- 新输出根：`/home/znsoft/my_first_formal_repo_faithful_v1/runs/faithful_standard_cl_v2`
- 新日志根：`/home/znsoft/my_first_formal_repo_faithful_v1/logs/faithful_standard_cl_v2`
- v2 Seq run：`/home/znsoft/my_first_formal_repo_faithful_v1/runs/faithful_standard_cl_v2/faithful_standard_cl_v2-s42-add2b19141`
- v2 Replay run：`/home/znsoft/my_first_formal_repo_faithful_v1/runs/faithful_standard_cl_v2/faithful_standard_cl_v2-s42-b8191ab54b`
- v2 LwF run：`/home/znsoft/my_first_formal_repo_faithful_v1/runs/faithful_standard_cl_v2/faithful_standard_cl_v2-s42-808fa21373`
- v2 EWC run：`/home/znsoft/my_first_formal_repo_faithful_v1/runs/faithful_standard_cl_v2/faithful_standard_cl_v2-s42-caccd0a008`
- v2 O-LoRA run：`/home/znsoft/my_first_formal_repo_faithful_v1/runs/faithful_standard_cl_v2/faithful_standard_cl_v2-s42-23c8f2c468`
- v2 Seq log：`/home/znsoft/my_first_formal_repo_faithful_v1/logs/faithful_standard_cl_v2/seq_lora_qwen3_4b_order1_seed42_eosfix1.log`
- v2 Replay log：`/home/znsoft/my_first_formal_repo_faithful_v1/logs/faithful_standard_cl_v2/replay_5pct_qwen3_4b_order1_seed42_eosfix1.log`
- v2 LwF log：`/home/znsoft/my_first_formal_repo_faithful_v1/logs/faithful_standard_cl_v2/lwf_qwen3_4b_order1_seed42_eosfix1.log`
- v2 EWC log：`/home/znsoft/my_first_formal_repo_faithful_v1/logs/faithful_standard_cl_v2/ewc_qwen3_4b_order1_seed42_eosfix1.log`
- v2 O-LoRA log：`/home/znsoft/my_first_formal_repo_faithful_v1/logs/faithful_standard_cl_v2/olora_qwen3_4b_order1_seed42_eosfix1.log`

五个闭环 cell 均已通过严格 v2 cell audit，GPU 3 已空闲。下一批建议先跑一个
`projected_lora` Qwen3-4B/Order-1/seed-42 cell，只有它通过后再跑一个
`sfor` cell。根据已观察到的 47-61 分钟 cell 总 wall，并计入 feature-SVD/BSR
开销，每个预计 60-90 分钟。GPU 0 当前仍被其他用户 PID `4070156` 占用，
因此初始两个 cell 必须在 GPU 3 串行。组 B/C 和 288-cell 主网格仍需用户确认，
且须先通过组 A 的单 cell 审计。
