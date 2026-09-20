# 基线来源与契约 / Baseline Lineage and Contracts

## 中文说明

| 配置名 | 参数化 | 历史状态 | 核心契约 |
| --- | --- | --- | --- |
| `seq_lora` | LoRA | 同一 adapter 连续更新 | 无保护下界 |
| `inc_lora` | LoRA | 每任务新增 rank block | 只控制容量，不含正交惩罚 |
| `olora` | LoRA | 冻结历史 block | 新 A 对历史 A 的软正交惩罚 |
| `projected_lora` | LoRA | B 始终可训练 | 对 A 梯度做历史特征 null-space 投影 |
| `replay_5pct` | LoRA | reservoir memory | 固定预算替换 5% 当前位置，不增加 step |
| `lwf` | LoRA | 上一阶段 adapter 快照 | 当前输入上的 teacher KL |
| `ewc` | LoRA | 参数均值与对角 Fisher | Fisher 加权距离惩罚 |
| `n_lora` | LoRA | 冻结历史 block | 当前有效 `BA` 的 L1 约束 |
| `sd_lora` | LoRA | task block 与可学习 gate | causal-LM adaptation |
| `inflora` | LoRA | task block 与 DualGPM | causal-LM adaptation |
| `cl_lora` | LoRA | general/specific adapter | causal-LM adaptation |
| `gorp` | full Q/V + LoRA | Adam 一阶矩基 | 联合投影 full/A/B 梯度 |
| `sfor` | LoRA | Task 1 后冻结 B | A gradient projection + WRP |
| `olora_bsr` (legacy) | LoRA | O-LoRA host | O-LoRA + projected-A BSR |
| `bod_olora` (legacy) | LoRA | O-LoRA host + effective-update loss | projected-A BSR + WRP |
| `olora_hard_only` | LoRA | O-LoRA host | bundled projected-A + initialization retraction + WRP; effective loss disabled |
| `olora_wrp_only` | LoRA | O-LoRA host | O-LoRA + post-step WRP only |
| `olora_effective_only` | LoRA | O-LoRA host | O-LoRA + effective-update drift only |
| `olora_bsr_clean` | LoRA | O-LoRA host | O-LoRA + effective-update drift + post-step WRP |
| `sd_lora_bsr` | LoRA | SD-LoRA host | SD-LoRA + BSR |
| `mature_sfor` | LoRA | 有界新增 B 列 | SFOR + adaptive subspace + bounded expansion |
| `per_task_lora` | LoRA | 每任务从基础模型重启 | 单任务 acquisition reference |
| `mtl_lora` | LoRA | 联合全部任务 | joint-training reference |
| `seqft` | full | 全参数连续更新 | Adaptive SVD 的无约束 full-FT control |
| `adaptive_svd_ft` | full | 全参数连续更新 | Sculpting 双侧 SVD 梯度投影 |
| `per_task_ft` / `mtl` | full | 单任务/联合 | full-FT reference |

### 两个容易混淆的名字

历史代码中的 **Base SVD** 实际是 LoRA A-gradient projection，B 仍可训练。新版主
实验使用更准确的名字 `projected_lora`；保留 `base_svd` 只是兼容原论文 recipe。

**Sculpting Subspaces** 的 Adaptive SVD 是另一个全参数方法：

```text
G_projected = G - U_high U_high^T G V_high V_high^T
r_l = mrr + I_l (trr - mrr),  mrr=0.1, trr=0.8
```

实现参考官方仓库 commit
`a5f91f6ae35053b42873f8a745809176439f62de`，但以论文公式为准。官方脚本中存在
固定 75% rank 与被注释的 adaptive 代码，不能把这些不一致直接复制成规范实现。
第一个任务不做历史子空间保护；完成任务后收集重要性，第二个任务开始保护。

### 适配来源

`inc_lora` 不是 InfLoRA，只保留为容量控制。数值主表中的适配版本固定到：

| 方法 | 官方来源 commit | LLM 适配边界 |
| --- | --- | --- |
| SD-LoRA | `8bacded6eb44786db071f66fb90a87dd660d94ea` | Qwen Q/V 替代视觉 Q/V，保留方向归一化与 magnitude gate |
| InfLoRA | `e08b00edd54f2f10cf2f9826eae7d44fdcb6354b` | masked token feature 替代 image patch，保留 DualGPM 与固定 A |
| CL-LoRA | `df4e74efe589ca1aa872d3843315ab6851192cf3` | token KL 替代分类 KD；明确省略三个视觉 classifier 机制 |
| GORP | `d4dbcdde8df6faea54c39823379a3003296fec7f` | 保留 Adam moment SVD 与 full/A/B 联合投影 |

### 逐项实现审计

| 方法 | 来源 | 公式与初始化 | 可训练范围与生命周期 |
| --- | --- | --- | --- |
| O-LoRA | `07117e1fc4a5f5ad9308a815a42cee8f46502dc8` | `sum(abs(A_old @ A_new.T))`；A Kaiming、B zero | rank-8 Q/V task block；历史 A/B bitwise freeze，当前 A/B 可训练 |
| N-LoRA | `7301afe5f0e3ef68461fda4b0d103dd83b2b6277` | `L1(scale * B_new @ A_new)`；官方 LoRA 初始化 | rank-8 Q/V task block；只约束当前 block，历史 block freeze |
| SD-LoRA | `8bacded6eb44786db071f66fb90a87dd660d94ea` | 历史 `BA` 方向归一化，gate 初值 0.8 | 历史方向 freeze、magnitude gate 可训练；每任务新增 rank-8 Q/V block |
| InfLoRA | `e08b00edd54f2f10cf2f9826eae7d44fdcb6354b` | masked feature SVD 初始化 A，除以 `sqrt(3)`；B zero | A 固定、当前 B 可训练；DualGPM 每任务更新，历史 block freeze |
| CL-LoRA | `df4e74efe589ca1aa872d3843315ab6851192cf3` | general A 用 seeded QR；temperature 2、KD 5、正交权重 `1e-4` | 前半层 shared、后半层 task-specific；Q/V only，每个 accumulation group 一次 optimizer step |
| GORP | `d4dbcdde8df6faea54c39823379a3003296fec7f` | Adam first moment SVD，默认 energy 0.95 | 选定 full Q/V 与 A/B 可训练；每任务新 optimizer/scheduler，历史 basis 累积 |

通用锚点同样固定公式：EWC 使用 `lambda / 2` 并按 100 个样本估计 Fisher；
LwF 使用 masked token KL、temperature-squared scaling；Replay-5% 只替换位置。

## English

The table above defines the executable method contracts. In particular,
historical Base SVD is exposed as `projected_lora`: it projects LoRA A
gradients while B remains trainable. It is not the full-parameter Adaptive SVD
method from Sculpting Subspaces.

The Adaptive SVD implementation follows the paper equation and adaptive
retention rule, not inconsistent fixed-rank fragments in the official scripts.
Task 1 is unconstrained because there is no learned historical task subspace.

`inc_lora` remains a capacity control and is not InfLoRA. The numerical rows
for SD-LoRA, InfLoRA, and CL-LoRA are causal-LM adaptations pinned to the source
commits above. Their preserved mechanisms and explicit omissions are part of
the manifest contract. GORP is the pinned causal-LM implementation with
full-rank Q/V and low-rank gradient projections, not an adapter-only rename.

The implementation-audit table records each pinned source, equation,
initialization, trainability boundary, lifecycle, default, and Q/V target. The
anchor conventions are fixed as well: EWC uses `lambda / 2` with a 100-example
Fisher estimate, LwF uses masked token KL with temperature-squared scaling, and
Replay-5% replaces positions without adding optimizer steps.
