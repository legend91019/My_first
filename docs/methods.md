# Method Contracts

All methods share the same task loop, optimizer, scheduler, checkpoints,
evaluation, and probes. A strategy may only alter loss, gradients, trainable
parameters, post-step parameters, and task-transition state.

## Baselines

- **SeqFT:** sequential rank-8 LoRA with no protection.
- **EWC:** Fisher-weighted distance from the previous task's trainable LoRA
  parameters. Fisher is estimated from declared task batches.
- **Base SVD:** project A gradients through a null projector derived from
  historical features. B remains trainable; current-task features cannot
  define the projector used for that same task.
- **O-LoRA:** append one rank-r block per task, freeze historical rows/columns,
  sum all blocks in the forward map, and penalize the new A rows against all
  historical A rows. Cumulative effective rank is recorded.
- **SD-LoRA:** task-wise expansion and historical-gradient masking without the
  O-LoRA soft A penalty.

## SFOR

Task 1 jointly trains A and B. B is frozen bitwise after Task 1. For historical
right-singular core `V_core`:

```text
P_null = I - V_core V_core^T
grad_A <- grad_A P_null
A_safe = A_before + (A_raw - A_before) P_null
```

`A_before` is captured immediately before `optimizer.step`; `A_raw` is read
immediately after it. WRP runs once per optimizer update, never per
micro-batch, and does not rewrite Adam state.

## Mature SFOR

For singular values `s`, select the smallest `k_var` whose cumulative squared
energy reaches tau, then clamp:

```text
k_layer = max(k_min, min(k_var, max_k))
```

At a transition, bounded SOBE requests new B columns. The actual increment is
`min(requested, max_rank-current_rank)`. Candidates are projected out of the
historical B span and orthonormalized in FP32. Zero A rows are appended, so
`B @ A` and the model output are unchanged at expansion. Old B columns receive
zero gradient; only new columns train for the current task and then freeze.

Each event records layer, rank before, requested delta, actual delta, rank
after, and cap. Save/reload includes optimizer state expanded with zero moments
for new parameter dimensions.

