# 方法契约 / Method Contracts

完整 baseline 来源与命名见 [baseline_lineage.md](baseline_lineage.md)。
Full baseline lineage and naming are documented in
[baseline_lineage.md](baseline_lineage.md).

## 中文说明

所有方法共用任务循环、optimizer、scheduler、评估、checkpoint 和 probe。策略只
能修改可训练参数、loss、gradient、optimizer-step 后参数和任务切换状态。

主表运行关闭机制 probe，只写预测与 score matrix；高频 `BA/BAx/KL/投影能量`
诊断只在 `revision/mechanism` 中严格执行，诊断失败不会伪装成主方法训练失败。
EWC 保存并累加所有历史任务的 Fisher 约束，而不是只覆盖保留最近任务。

- `seqft` 是无保护 sequential **full fine-tuning**。
- `seq_lora` 是无保护 sequential **LoRA**。
- `projected_lora` 是历史 Base SVD 的准确命名：投影 A gradient，B 保持可训练。
- `adaptive_svd_ft` 是 Sculpting 的 full-parameter 双侧 SVD 投影，不是 Base SVD。
- `sd_lora`、`inflora`、`cl_lora` 是保留原方法核心机制的 causal-LM adaptation。
- `gorp` 同时训练选定 full Q/V 权重与低秩因子，并使用 Adam 一阶矩投影。
- `sfor` 是 Freeze-B + A-gradient projection + WRP 的 hard repair；另有
  O-LoRA + BSR 和归档的 SD-LoRA + BSR 扩展。
- `olora_hard_only` 是旧 `bod_olora` 的硬保护消融（A-gradient projection、
  初始化回撤、WRP），`olora_effective_only` 只保留 effective-update drift loss；
  二者与 `bod_olora` 不进入主表。

SFOR 在 Task 1 联合训练 A/B，之后冻结 B。对历史右奇异核心：

```text
P_null = I - V_core V_core^T
grad_A <- grad_A P_null
A_safe = A_before + (A_raw - A_before) P_null
```

WRP 在每个真实 optimizer update 后执行一次，不按 micro-batch 执行，也不重写 Adam
moment。Mature SFOR 扩 rank 时保留原 LoRA scaling；新增 B 列对历史 B 正交，新增 A
行为零，因此扩展瞬间真实 `BA` 与模型输出不变。历史 B 列梯度为零，actual growth
受 max rank 限制并独立记录。

## English

All methods share one task loop, optimizer, scheduler, evaluator, checkpoint
format, and probe contract. A strategy may alter trainability, loss,
gradients, post-step parameters, and task-transition state only.

Main-table runs disable mechanism probes and write predictions plus the score
matrix. High-frequency `BA/BAx/KL/projection-energy` diagnostics remain strict
in `revision/mechanism`, so a diagnostic failure is not reported as a training
failure. EWC accumulates Fisher constraints for every historical task rather
than overwriting all but the most recent task.

`seqft` is sequential full fine-tuning, while `seq_lora` is sequential LoRA.
`projected_lora` is the renamed historical Base SVD LoRA baseline;
`adaptive_svd_ft` is the separate full-parameter Sculpting baseline.

The released main table has 15 methods, including Incremental LoRA and Mature
SFOR.
SD-LoRA, InfLoRA, and CL-LoRA are explicit
causal-LM adaptations. GORP trains selected full Q/V weights together with its
low-rank factors. SFOR is the Freeze-B + A-gradient projection + WRP hard
repair. O-LoRA + BSR tests transfer to a rank-growing host; the historical
SD-LoRA + BSR extension remains archival.
The isolated `olora_hard_only` ablation keeps the legacy BOD hard package
(A-gradient projection, initialization retraction, and WRP) while setting the
effective-update drift weight to zero; `olora_effective_only` keeps only that
loss. Neither is part of the main table.

SFOR jointly trains A/B on Task 1, freezes B afterward, projects A gradients,
and applies WRP once per real optimizer update. Mature SFOR preserves the
existing LoRA scaling during bounded rank expansion. Orthogonal new B columns
and zero new A rows keep the effective `BA` map unchanged at expansion; actual
growth is capped and recorded separately from requested growth.
