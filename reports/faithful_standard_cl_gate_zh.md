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

当前仅允许在空闲 GPU 3 上按 `seq_lora -> replay_5pct -> lwf` 重跑。三者
全部通过严格 cell audit 后，才继续 EWC 和 O-LoRA；尚未放行组 A/B/C 或
288-cell 主网格。
