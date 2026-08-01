# seq_lora fidelity audit

Verdict: **pass as a protocol control**. This is the no-retention sequential-LoRA control, not a claim that one particular paper owns the method.

## Evidence and formula

There is no method-specific official repository. The implementation is `SeqLoraStrategy` in `src/sfor_cl/methods/seq_lora.py`; the shared optimizer is `src/sfor_cl/training/optimizer.py`. For task `t`, it minimizes only autoregressive cross entropy `L_t(theta, A, B)` and carries the same adapter into task `t+1`.

## Fidelity matrix

| Item | Frozen implementation |
|---|---|
| LoRA blocks / A-B update | One shared rank-8 Q/V adapter; A and B remain trainable for every task. |
| Frozen scope / regularizer | Base model frozen; no historical block freeze, projection, replay, teacher, Fisher, or extra loss. |
| Optimizer / scheduler | AdamW, LR 1e-4, weight decay 0, constant schedule, one epoch, batch 1 x accumulation 8. |
| Capacity / inference | Constant adapter capacity; the shared adapter is active for all tasks at inference. |
| Task ID | No task ID is consumed by the model or adapter router. Dataset identity is present only in the shared prompt. |
| Method hyperparameters | None beyond the frozen shared LoRA/training protocol. |
| Cost accounting | No auxiliary forward; trainable/stored parameters, optimizer steps, GPU peak, and wall time are recorded per stage. |

Differences: Qwen3 and the explicit-field prompt are shared protocol adaptations. This control can be compared only to methods run with the identical contract/hash.
