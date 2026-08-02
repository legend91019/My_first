# lwf fidelity audit

Verdict: **adapted** from Learning without Forgetting to causal-LM token prediction.

## Evidence and formula

Implementation: `src/sfor_cl/methods/lwf.py`; runner teacher path in `src/sfor_cl/training/runner.py`. For tasks after the first, `L = L_CE + lambda T^2 KL(p_teacher/T || p_student/T)` over non-ignored answer tokens. Defaults are `T=2`, `lambda=1`.

## Fidelity matrix

| Item | Frozen implementation |
|---|---|
| LoRA blocks / A-B update | One shared Q/V adapter; A and B update. |
| Teacher / freeze | A detached snapshot of all trainable parameters is captured at each task boundary and evaluated functionally in eval mode. |
| Regularizer | Masked token-level KL, not image-class logits; CE and KD are accumulated with the same gradient divisor. |
| Optimizer / scheduler | Shared AdamW/constant protocol. |
| Replay / Fisher | None. One extra teacher forward per training microbatch after Task 1. |
| Capacity / inference | Constant deployed adapter; one trainable-parameter snapshot is needed only while training the next task. |
| Task ID | No inference task ID or router. |
| Hyperparameters / cost | Temperature and weight are method-specific and locked before main runs; auxiliary forwards plus per-stage raw KL, weighted KL, total loss, and weighted-KL/CE are recorded in the v2 protocol manifest. |

Differences: the original LwF classification objective distills old class outputs. This LLM adaptation distills only supervised answer-token positions and is not an exact reproduction of the vision loss.
