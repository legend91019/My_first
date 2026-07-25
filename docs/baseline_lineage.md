# 基线来源与契约 / Baseline Lineage and Contracts

## 中文说明

| 配置名 | 参数化 | 历史状态 | 核心契约 |
| --- | --- | --- | --- |
| `seq_lora` | LoRA | 同一 adapter 连续更新 | 无保护下界 |
| `inc_lora` | LoRA | 每任务新增 rank block | 只控制容量，不含正交惩罚 |
| `olora` | LoRA | 冻结历史 block | 新 A 对历史 A 的软正交惩罚 |
| `projected_lora` | LoRA | B 始终可训练 | 对 A 梯度做历史特征 null-space 投影 |
| `replay` | LoRA | reservoir memory | 当前数据与历史样本重放 |
| `lwf` | LoRA | 上一阶段 adapter 快照 | 当前输入上的 teacher KL |
| `ewc` | LoRA | 参数均值与对角 Fisher | Fisher 加权距离惩罚 |
| `sfor` | LoRA | Task 1 后冻结 B | A gradient projection + WRP |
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

### InfLoRA 说明

`inc_lora` 不是 InfLoRA。InfLoRA 的公开实现与主要实验是 class-incremental vision
设置，分类头、task identity、feature covariance 和 adapter 路由与本仓库的生成式
LLM 协议并不一一对应。本轮借鉴其 baseline 分类和报告结构，但不声称已经做了忠实
LLM 端口。若后续加入，必须单独写适配规范和单元测试，不能把 `inc_lora` 改名冒充。

## English

The table above defines the executable method contracts. In particular,
historical Base SVD is exposed as `projected_lora`: it projects LoRA A
gradients while B remains trainable. It is not the full-parameter Adaptive SVD
method from Sculpting Subspaces.

The Adaptive SVD implementation follows the paper equation and adaptive
retention rule, not inconsistent fixed-rank fragments in the official scripts.
Task 1 is unconstrained because there is no learned historical task subspace.

`inc_lora` is a capacity control, not InfLoRA. The public InfLoRA protocol is
class-incremental vision and does not directly specify a causal-LM port. This
revision borrows its experiment-organization lessons but does not claim an
unfaithful rename as an implemented baseline.
