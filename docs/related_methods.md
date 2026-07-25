# Related Baselines / 相关基线边界

## 中文

- **N-LoRA**：本仓库实现了 task-wise adapter block，并对当前任务真实有效更新
  `B @ A` 施加 L1 稀疏正则；不是对单独的 A 或 B 范数做替代惩罚。
- **GORP**：原论文需要由 Adam 一阶矩构造全参数低秩梯度空间，并同时投影全参数与
  LoRA 梯度。当前 runner 的 LoRA hooks 不能忠实表达这个全参数更新，因此暂不将
  同名近似放入主表。
- **OLieRA**：原论文的核心是 `W <- W ⊙ exp(ΔW)` 的乘法更新和有效参数空间约束。
  当前模型工厂冻结 base weight，只支持 additive LoRA；在增加模型权重更新 hook、
  checkpoint 恢复和数值稳定性测试前，不把 adapter penalty 冒充 OLieRA。
- **SeqLoRA (arXiv:2605.22743)**：其 Stable Diffusion 任务冻结的是另一种记号下的
  `B_seq`，对应本仓库标准记号的 routing `A`；SFOR 冻结的是 output `B`。它可启发
  task-wise learn-then-freeze 消融，但不应直接作为 LLM 数值基线。

## English

- **N-LoRA** is implemented with task-wise adapter blocks and an L1 penalty on
  the current task's effective update `B @ A`, rather than a proxy matrix norm.
- **GORP** requires Adam-first-moment full-parameter low-rank gradient spaces and
  projections for both full and LoRA gradients. The current adapter-only runner
  cannot claim a faithful implementation, so it is excluded from the main table.
- **OLieRA** requires multiplicative updates `W <- W ⊙ exp(ΔW)` and effective-space
  constraints. Until model-weight hooks, checkpoint recovery, and stability tests
  exist, an additive adapter penalty must not be labelled OLieRA.
- **SeqLoRA (arXiv:2605.22743)** freezes the factor called `B_seq`, which maps to
  routing `A` in this repository's notation; SFOR freezes output `B`. It is useful
  for a learn-then-freeze ablation, not as a direct LLM numerical baseline.
