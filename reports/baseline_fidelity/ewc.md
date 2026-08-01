# ewc fidelity audit

Verdict: **adapted** to LoRA parameters in a causal LM.

## Evidence and formula

Implementation: `src/sfor_cl/methods/ewc.py` and `estimate_diagonal_fisher` in `src/sfor_cl/training/runner.py`. After task `k`, the empirical diagonal Fisher is `F_i = mean_n (d L_n / d theta_i)^2`; later loss adds `(lambda/2) sum_k sum_i F_i^k (theta_i-theta_i^k)^2`.

## Fidelity matrix

| Item | Frozen implementation |
|---|---|
| LoRA blocks / A-B update | One shared Q/V adapter; A and B update. EWC tracks only parameters that are trainable under the common PEFT model. |
| Fisher / freeze | Exactly 100 training examples after each stage, model in eval mode, per-example gradients; means/Fisher stored on CPU. |
| Regularizer | Sum over all previous task states; default lambda 1000. |
| Optimizer / scheduler | Shared AdamW/constant protocol. |
| Teacher / replay | None; Fisher estimation adds 100 single-example forwards/backwards per task. |
| Capacity / inference | Constant adapter; Fisher and means grow linearly with tasks during training and are not needed for prediction. |
| Task ID | No inference task ID. |
| Cost accounting | Fisher sample count is asserted and stored with auxiliary resource metrics. |

Differences: this is online sequential accumulation of per-task diagonal penalties on LoRA parameters, not full-model EWC. Lambda must be selected on shared validation data, never the test set.
