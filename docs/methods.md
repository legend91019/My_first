# 方法契约 / Method Contracts

## 中文说明

所有方法共用任务循环、optimizer、scheduler、checkpoint、评估和 probe。策略只能
修改 loss、梯度、可训练参数、step 后参数和任务切换状态。

### Baselines

- **SeqFT：** 不做保护的顺序 rank-8 LoRA 微调。
- **EWC：** 对上一任务可训练 LoRA 参数施加 Fisher 加权距离；Fisher 由声明的
  任务 batch 估计。
- **Base SVD：** 用历史特征构造 null projector，并投影 A 梯度。B 保持可训练；
  当前任务特征不能定义该任务正在使用的 projector。
- **O-LoRA：** 每任务追加一个 rank-r block，冻结历史行/列，前向累加所有 block，
  并惩罚新 A 与全部历史 A 的非正交分量；记录累计有效 rank。
- **SD-LoRA：** 每任务 rank `+8`，屏蔽历史梯度，不使用 O-LoRA 的软 A 惩罚；
  五任务从 rank 8 增长到 40。

### SFOR

Task 1 联合训练 A 与 B，之后逐位冻结 B。对历史右奇异核心 `V_core`：

```text
P_null = I - V_core V_core^T
grad_A <- grad_A P_null
A_safe = A_before + (A_raw - A_before) P_null
```

`A_before` 在 `optimizer.step` 前立即捕获，`A_raw` 在 step 后立即读取。WRP 每个
optimizer update 只运行一次，不按 micro-batch 运行，也不重写 Adam 状态。

### Mature SFOR

对奇异值 `s`，选择累计平方能量达到 tau 的最小 `k_var`，然后裁剪：

```text
k_layer = max(k_min, min(k_var, max_k))
```

任务切换时，有界 SOBE 请求新的 B 列，实际增长为
`min(requested, max_rank-current_rank)`。候选列在 FP32 中移除历史 B span 分量并
正交归一；A 追加零行，因此扩秩瞬间 `B @ A` 和模型输出不变。历史 B 列梯度为
零，只有新列在当前任务训练，任务结束后也被冻结。

每个事件记录 layer、增长前 rank、请求增量、实际增量、增长后 rank 和上限。
保存/加载时，optimizer 新维度的 moment 以零扩展。

## English

All methods share the task loop, optimizer, scheduler, checkpoints,
evaluation, and probes. A strategy may only alter loss, gradients, trainable
parameters, post-step parameters, and task-transition state.

### Baselines

- **SeqFT:** sequential rank-8 LoRA fine-tuning without protection.
- **EWC:** Fisher-weighted distance from the previous task's trainable LoRA
  parameters; Fisher is estimated from declared task batches.
- **Base SVD:** project A gradients through a null projector derived from
  historical features. B remains trainable, and current-task features cannot
  define the projector used for the same task.
- **O-LoRA:** append one rank-r block per task, freeze historical rows/columns,
  sum all blocks in the forward map, and penalize new A rows against all
  historical A rows. Cumulative effective rank is recorded.
- **SD-LoRA:** expand rank by 8 per task and mask historical gradients without
  the O-LoRA soft A penalty; five tasks grow rank from 8 to 40.

### SFOR

Task 1 jointly trains A and B. B is frozen bitwise after Task 1. For historical
right-singular core `V_core`:

```text
P_null = I - V_core V_core^T
grad_A <- grad_A P_null
A_safe = A_before + (A_raw - A_before) P_null
```

`A_before` is captured immediately before `optimizer.step`; `A_raw` is read
immediately afterward. WRP runs once per optimizer update, never per
micro-batch, and does not rewrite Adam state.

### Mature SFOR

For singular values `s`, select the smallest `k_var` whose cumulative squared
energy reaches tau, then clamp:

```text
k_layer = max(k_min, min(k_var, max_k))
```

At a transition, bounded SOBE requests new B columns. Actual growth is
`min(requested, max_rank-current_rank)`. Candidates are projected out of the
historical B span and orthonormalized in FP32. Zero A rows are appended, so
`B @ A` and model output are unchanged at expansion. Historical B columns
receive zero gradient; only new columns train for the current task and then
freeze.

Each event records layer, rank before, requested delta, actual delta, rank
after, and cap. Save/load expands optimizer moments with zeros for new
dimensions.

