# olora fidelity audit

Verdict: **adapted; faithful v3 implementation invariants passed, zero-illegal empirical release blocked, official numerical anchor unavailable in the declared environment**.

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

Differences: official code targets T5/LLaMA and its LLaMA schedule changes LR after Task 1. Qwen3 and one common LR remain protocol adaptations. The v2 explicit-field prompt, constrained decoding, and 200-row test were incorrect for the faithful main path; that cell now supports only formula, block-growth, freeze, and finite-state diagnosis. The remote model root contains only Qwen3-4B, so an official-code/official-model numerical anchor cannot be run without adding a different model and environment. The literal-prompt/free-generation/full-test v3 cell completed with correct formulas, rank growth, bitwise historical freezing, finite state, and cost accounting, but produced 32 illegal outputs across 76,000 stage predictions (all counted wrong), so it does not pass the declared hard-zero release gate. Paper absolute scores remain non-comparable.
