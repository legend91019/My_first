# olora fidelity audit

Verdict: **adapted; Qwen behavioral gate passed, official numerical anchor unavailable in the declared environment**.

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

Differences: official code targets T5/LLaMA and its LLaMA schedule changes LR after Task 1. Qwen3, explicit prompt fields, constrained manifest-Option decoding, and one common LR are protocol adaptations. The remote model root contains only Qwen3-4B, so an official-code/official-model numerical anchor cannot be run without adding a different model and environment. The Qwen3-4B/Order-1/seed-42 v2 cell passed formula, block-growth, freeze, finite-state, and zero-illegal-label behavioral checks; paper absolute scores remain non-comparable.
