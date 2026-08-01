# olora fidelity audit

Verdict: **adapted; reference anchor required before main-table release**.

## Evidence and formula

Paper/repository: O-LoRA, `cmnfriend/O-LoRA`, commit `07117e1fc4a5f5ad9308a815a42cee8f46502dc8`; local official checkout at the same commit. Implementation: `src/sfor_cl/methods/olora.py`. For task `t>1`, it adds `lambda sum_l ||A_l^{old} (A_l^t)^T||_1` to CE, matching the official row-subspace orthogonality intent.

## Fidelity matrix

| Item | Frozen implementation |
|---|---|
| LoRA blocks / A-B update | A fresh rank-8 Q/V block per task; current A/B train, historical A/B are frozen. |
| Regularizer | L1 sum of historical-current A inner products; default lambda 0.5. |
| Optimizer / scheduler | Shared Qwen protocol (1e-4 constant for every task), intentionally different from official LLaMA task-1 LR 1e-3. |
| Teacher / Fisher / replay | None. |
| Capacity / inference | Rank grows by 8/task; cumulative blocks all remain active, so no task-ID router is used. |
| Freeze audit | Historical slices are snapshotted and must be bitwise unchanged after each task. |
| Cost accounting | Trainable/stored parameters, steps, loss, wall/GPU time, and memory are recorded. |

Differences: official code targets T5/LLaMA and its LLaMA schedule changes LR after Task 1. Qwen3, explicit prompt fields, and one common LR are protocol adaptations. Only a same-model/same-data anchor can test numerical agreement; paper absolute scores are not comparable.
