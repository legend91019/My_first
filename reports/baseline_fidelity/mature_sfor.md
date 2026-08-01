# mature_sfor fidelity audit

Verdict: **adapted internal extension** of SFOR with bounded rank growth.

## Evidence and formula

Implementation: `src/sfor_cl/methods/mature_sfor.py` plus the SFOR/BSR primitives. It applies the same historical-feature projection and optional WRP, then expands rank by a fixed step subject to `max_rank`; expansion preserves the effective update by maintaining PEFT scaling.

## Fidelity matrix

| Item | Frozen implementation |
|---|---|
| LoRA blocks / A-B update | Shared Q/V adapter; rank may expand at task boundaries. B protection/projection/WRP follow the configured mature-SFOR mechanism. |
| Freeze / regularizer | Historical function is protected by projection and repair; no teacher/replay/Fisher loss. |
| Optimizer / scheduler | Optimizer is rebuilt for the resized trainable state; shared constant protocol. |
| Capacity / inference | Starts rank 8, expansion step 2 for Qwen preset, bounded by max rank 13; one adapter active without task ID. |
| Method hyperparameters | tau 0.95, max_k 32, expansion step 2, max rank 13 in the Qwen preset. |
| Cost accounting | Rank events, stored/trainable parameters, feature-SVD cost, WRP violations, memory, and wall time are persisted. |

Differences: this is a project method/ablation rather than an official external baseline. It must be reported separately from fixed-rank SFOR and never used to redefine SFOR after seeing test scores.
