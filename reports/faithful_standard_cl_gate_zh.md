# SFOR 官方 Standard CL 阶段报告

更新时间：2026-08-03

## 当前结论

faithful 主协议现为 `official_cl_benchmark_v3`，run/log namespace 为
`faithful_standard_cl_v3`。它复用不可变的官方数据资产，资产 hash 为
`2479ca9a8868ac70167faa8317dd6742e99c5a51ddcfbf17dcf84e3c025e716b`，
但协议身份全新，不能复用 v1/v2 的 complete manifest。

审查提出的两个 P1 和 prompt P2 均成立。官方 O-LoRA 使用自由生成、标准化后
整串 exact match，并对每任务全部 7,600 条 test 评估；200 条限制仅用于
validation。官方字面 prompt 为 `Task:TC`、`Dataset:<name>`、instruction 文本、
`Option: ... `、原始 sentence 和 `Answer:`，没有额外 `Instruction:` 或外层
`Text:` 字段。自由生成的非法输出计错，并单独报告。

因此 v3 放行门槛不是“非法率必须为零”，而是：非法输出必须完整统计；
不存在标签表、parser、reference 泄漏或系统性生成故障；非法输出按错误计分。

因此 v1 是 enhanced-prompt/free/200 诊断，v2 是
enhanced-prompt/constrained/200 闭集诊断。v2 的 `0/2000` 非法标签由 label trie
保证，不能证明模型自然输出合法 Options。v1/v2 的任何分数均不得进入 faithful
主表。新的 v3 验证与 checkpoint 诊断结果将在实际执行后补录到本报告。

2026-08-03 在声明的远端环境完成新鲜验证：
`230 passed, 1336 subtests passed in 10.03s`；本地 ruff 与
`git diff --check` 通过。资产验证器复现来源 commit
`07117e1fc4a5f5ad9308a815a42cee8f46502dc8`、资产 hash
`2479ca9a8868ac70167faa8317dd6742e99c5a51ddcfbf17dcf84e3c025e716b`，
并确认每任务 7,600 条 source test。五个首批方法在 v1/v2/v3 上共 15 个配置
dry-run 全部通过；五个 v3 方法的共享协议摘要均为 `bc543de70514`。

## 现有 Seq-LoRA checkpoint 三路诊断

在不训练的条件下恢复 v2 最终 checkpoint，其 SHA-256 为
`4ae1c9f4fae782617fbb9ddd0ce9563cfbfa0d05fd5dc6c231523447acc5881c`，
并保持原 enhanced prompt 完成三路评估。

| 设置 | Accuracy | 非法 | 行数 | Wall | 峰值 allocated / reserved |
|---|---:|---:|---:|---:|---:|
| constrained 200 | 0.797500 | 0 | 800 | 29.34s | 9,015,472,128 / 9,630,121,984 |
| free 200 | 0.797500 | 0 | 800 | 28.59s | 9,015,472,128 / 9,630,121,984 |
| free 7600 | 0.809671 | 4 | 30,400 | 1081.42s | 9,921,478,656 / 11,259,609,088 |

| 任务 | constrained 200 | free 200 | free 7600 | 完整测试非法数 |
|---|---:|---:|---:|---:|
| DBpedia | 0.985000 | 0.985000 | 0.984211 | 0/7600 |
| Amazon | 0.585000 | 0.585000 | 0.628553 | 0/7600 |
| Yahoo | 0.705000 | 0.705000 | 0.727237 | 4/7600 |
| AG News | 0.915000 | 0.915000 | 0.898684 | 0/7600 |

对该 checkpoint，constrained/free 200 的 raw predictions 全部逐条相同，完整
评估的前 200 条也逐条复现单独 free-200。它不能证明 constrained decoding
faithful：完整自由生成发现了小样本未覆盖的 4 个 Yahoo 越界输出（`History`
三次、`Pets` 一次）。完整测试 accuracy 比 200-row 诊断高 1.217 个百分点，
Amazon 单任务偏移 4.355 个百分点。这同时证实测试规模效应具有实质影响，并
说明标签合法性必须在自由生成下观测。

## v3 Order-1 / seed-42 faithful 门禁结果

所有已完成 cell 均使用官方字面 prompt、自由 greedy、标准化整串 exact match，并对
每任务全部 7,600 条 test 评估。以下仍是单 seed 门禁，不是 order 聚合或主表。

| 方法 | AA | LA | BWT | FM | 非法（全部阶段） | 非法（最终矩阵） | Cell wall |
|---|---:|---:|---:|---:|---:|---:|---:|
| Seq-LoRA | 0.811382 | 0.823224 | -0.015789 | 0.015789 | 0/76,000 | 0/30,400 | 5,499.2s |
| Replay-5% | 0.813158 | 0.821086 | -0.010570 | 0.010570 | 1/76,000 | 1/30,400 | 5,467.2s |
| LwF | 0.788980 | 0.792500 | -0.004693 | 0.004912 | 332/76,000 | 315/30,400 | 6,174.3s |
| EWC | 0.812039 | 0.818750 | -0.008947 | 0.008947 | 1/76,000 | 1/30,400 | 6,191.0s |
| O-LoRA | 0.806382 | 0.819342 | -0.017281 | 0.017325 | 32/76,000 | 25/30,400 | 5,839.0s |

```text
seq_lora
[0.988947]
[0.988684, 0.638816]
[0.977895, 0.601053, 0.757763]
[0.980526, 0.619474, 0.738158, 0.907368]

replay_5pct
[0.989211]
[0.987763, 0.636711]
[0.984868, 0.599211, 0.754474]
[0.985395, 0.609605, 0.753684, 0.903947]

lwf
[0.988421]
[0.988684, 0.591184]
[0.989079, 0.581447, 0.737763]
[0.989211, 0.578026, 0.736053, 0.852632]

ewc
[0.988289]
[0.988026, 0.637500]
[0.982632, 0.621579, 0.751184]
[0.987632, 0.629342, 0.733158, 0.898026]

olora
[0.987368]
[0.987500, 0.633289]
[0.983947, 0.567368, 0.750526]
[0.987105, 0.609079, 0.723158, 0.906184]
```

所有已完成 cell 都训练 29,000 个样本、执行 3,625 optimizer steps，阶段拆分为
`10000/5000/10000/4000` 样本与 `1250/625/1250/500` steps。Seq-LoRA
训练 wall 为 2,566.31 秒，四次累计评估 wall 合计 2,917.46 秒，峰值
allocated/reserved 为 59,643,126,272/70,380,421,120 bytes。O-LoRA 训练 wall
为 2,879.07 秒，评估合计 2,943.78 秒，峰值为
59,808,276,992/70,617,399,296 bytes。Replay 训练 wall 为 2,555.61 秒，评估
合计 2,898.90 秒，cell wall 为 5,467.2 秒，峰值为
59,643,126,272/70,380,421,120 bytes。所有 loss、checkpoint tensor 与 Adam
state 均有限。

LwF 训练 wall 为 3,258.78 秒，评估合计 2,902.83 秒，cell wall 为 6,174.3 秒；
峰值 allocated/reserved 为 59,654,923,264/70,411,878,400 bytes。teacher forward
精确为 `0/5000/10000/4000`；每阶段 total 均在浮点容差内等于 CE 加 weighted KL，
所有扫描 tensor 均有限。

EWC 训练 wall 为 3,284.00 秒，评估合计 2,892.66 秒，cell wall 为 6,191.0 秒；
峰值 allocated/reserved 为 59,643,126,272/70,434,947,072 bytes。Fisher 样本
精确为 `100/100/100/100`，在共享 optimizer-step 预算外增加 400 次单样本
forward/backward。float32 mean+Fisher 状态按
`23,592,960 -> 47,185,920 -> 70,778,880 -> 94,371,840` bytes 增长，部署 adapter
容量保持 2,949,120 参数。5,184 个扫描数组均有限，Fisher 全部非负，最终历史
状态端点 penalty 为 0.029368。

O-LoRA stored capacity 精确按
`2,949,120 -> 5,898,240 -> 8,847,360 -> 11,796,480` 增长；72 个 Q/V 层分别
具有 1/2/3/4 个 rank-8 spans。独立跨相邻 checkpoint 比较中，每次 144 个
历史 A/B slices 均零位级变化。Stage 2/3/4 末端乘 lambda 后的 A 正交 penalty
为 `0.288163`、`0.396980`、`0.497219`。

Seq-LoRA 通过 faithful 协议对照门禁。O-LoRA verdict 为
`adapted; behavioral and implementation gate passed, with 0.0421% free-generation invalid outputs reported`。
其最终阶段非法输出包括
一个 DBpedia 越界类别、16 个 Amazon 冗长续写、7 个 Yahoo 越界/解释输出和
一个 AG News 冗长续写，全部计错。审计未发现标签表、parser、reference 泄漏或
系统性生成故障。即使最终 25 个非法输出全部改为正确，O-LoRA AA 也最多约为
0.807204，仍低于 Seq-LoRA 的 0.811382。当前 0.500 个百分点差异只有一个 seed，
不能视为稳定排名，也不得据此调参。Replay-5% 的 adapted 行为/实现门禁同样
通过；replacement 精确为 `0/250/500/200`，最终 reservoir 在见过 29,000 条后
保留 500 条，唯一非法输出是 AG News 冗长续写且已计错。

LwF 的 adapted 实现/协议门禁同样通过，非法输出全部披露而不是作为 hard-zero
阻塞项。但其集中行为必须说明：最终 AG News 的 302 个非法输出中，298 个生成了
`Science`，而官方完整 Option 是 `Science or Technology`。这是自由生成下的方法/
模型类别前缀塌缩，不是 parser、标签表、reference 泄漏或解码器故障；官方 exact
match 仍将其全部计错。五方法 anchor 已完成，Projected LoRA 与 SFOR 暂停等待
阶段审阅。

EWC 的 adapted 实现/协议门禁通过。唯一非法输出是 Yahoo 的 `Law & Legal`，不在
官方 Options 中，已计错；审计未发现 parser、标签表、reference 泄漏或系统性生成
故障。五个 v3 cell 的 canonical protocol-contract SHA-256 均为
`27d9c5dfdaf2efc726f179821981e6ed27ee1c68d2c0ae1df5374a682c4681b9`。

## v2 Order-1 / seed-42 闭集诊断结果

以下是历史 constrained decoding、每任务 200 条的诊断结果。它们是单 cell，
不是每个 order 的三 seed 聚合，也不是 faithful 主表结果。审计器从四阶段
矩阵重新计算 AA/LA/BWT/FM，并将 2,000 条保存预测与 manifest Options 比对，
但输出合法性由解码器强制保证。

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
| pass | `seq_lora` 协议对照通过 faithful v3 cell |
| adapted | `replay_5pct`、`lwf`、`ewc`、`olora`、`inc_lora`、`projected_lora`、`n_lora`、`sd_lora`、`inflora`、`cl_lora`、`gorp`、`sfor`、`mature_sfor`、`olora_bsr`、`sd_lora_bsr` |
| blocked | 不因自由生成非法率阻塞任何方法；后续组仍按分阶段审阅暂停 |
| fail | 文档审计尚未确认任何方法为 fail |

`inflora` 和 `cl_lora` 已明确标为视觉方法的 LLM adaptation。
`projected_lora` 是仅投影消融；Projected LoRA 加 BSR 即 `sfor`，不重复计数。
各方法差异和官方 commit 证据保留在 `reports/baseline_fidelity/<method>.md`。

当前声明环境不具备官方 O-LoRA 数值 reference anchor 条件：远端模型根目录只有
Qwen3-4B（7.6 GiB），而官方仓库针对 T5/LLaMA。把官方脚本移植到 Qwen 本身
就是 adaptation，不能称为“官方代码/官方模型”锚点。因此 v2 O-LoRA cell 只
验证 block 增长、冻结、有限值、公式与开销统计；其分数和排名不是 faithful
实证证据。

## v1 free-200 诊断结果（不得进入 faithful 主表）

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
- v2 诊断输出根：`/home/znsoft/my_first_formal_repo_faithful_v1/runs/faithful_standard_cl_v2`
- v2 诊断日志根：`/home/znsoft/my_first_formal_repo_faithful_v1/logs/faithful_standard_cl_v2`
- v3 输出根：`/home/znsoft/my_first_formal_repo_faithful_v1/runs/faithful_standard_cl_v3`
- v3 日志根：`/home/znsoft/my_first_formal_repo_faithful_v1/logs/faithful_standard_cl_v3`
- checkpoint 诊断根：`/home/znsoft/my_first_formal_repo_faithful_v1/runs/faithful_standard_cl_v3_diagnostics`
- 已完成 checkpoint 诊断：`/home/znsoft/my_first_formal_repo_faithful_v1/runs/faithful_standard_cl_v3_diagnostics/faithful_standard_cl_v2-s42-add2b19141-4ae1c9f4fae7`
- checkpoint 诊断日志：`/home/znsoft/my_first_formal_repo_faithful_v1/logs/faithful_standard_cl_v3/seq_lora_v2_checkpoint_3way_20260802T230834+0800.log`
- v3 Seq run：`/home/znsoft/my_first_formal_repo_faithful_v1/runs/faithful_standard_cl_v3/faithful_standard_cl_v3-s42-3ed9f454fb`
- v3 Seq log：`/home/znsoft/my_first_formal_repo_faithful_v1/logs/faithful_standard_cl_v3/seq_lora_qwen3_4b_order1_seed42_20260802T233237+0800.log`
- v3 O-LoRA run：`/home/znsoft/my_first_formal_repo_faithful_v1/runs/faithful_standard_cl_v3/faithful_standard_cl_v3-s42-ad15019e4c`
- v3 O-LoRA log：`/home/znsoft/my_first_formal_repo_faithful_v1/logs/faithful_standard_cl_v3/olora_qwen3_4b_order1_seed42_20260803T080205+0800.log`
- v3 Replay run：`/home/znsoft/my_first_formal_repo_faithful_v1/runs/faithful_standard_cl_v3/faithful_standard_cl_v3-s42-03e161f36a`
- v3 Replay log：`/home/znsoft/my_first_formal_repo_faithful_v1/logs/faithful_standard_cl_v3/replay_5pct_qwen3_4b_order1_seed42_20260803T100757+0800.log`
- v3 LwF run：`/home/znsoft/my_first_formal_repo_faithful_v1/runs/faithful_standard_cl_v3/faithful_standard_cl_v3-s42-cc56595c2e`
- v3 LwF log：`/home/znsoft/my_first_formal_repo_faithful_v1/logs/faithful_standard_cl_v3/lwf_qwen3_4b_order1_seed42_20260803T114639+0800.log`
- v3 EWC run：`/home/znsoft/my_first_formal_repo_faithful_v1/runs/faithful_standard_cl_v3/faithful_standard_cl_v3-s42-8f1826d3dc`
- v3 EWC log：`/home/znsoft/my_first_formal_repo_faithful_v1/logs/faithful_standard_cl_v3/ewc_qwen3_4b_order1_seed42_20260803T134029+0800.log`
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

字面 prompt v3 Seq/Replay/LwF/EWC/O-LoRA cell 均已完成，五者各自适用的协议和
实现门禁均通过。非法输出完整披露并计错，不设置 hard-zero 放行规则。五方法
anchor 已闭合，但 Projected LoRA、SFOR、组 A/B/C 和 288-cell 网格继续暂停等待
分阶段审阅；不得用约束解码隐藏自由生成的非法输出。
