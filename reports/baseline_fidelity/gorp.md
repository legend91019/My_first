# gorp fidelity audit

Verdict: **adapted, parameter-unmatched by method definition**.

## Evidence and formula

Paper/repository: GORP, `Wcxwcxw/GORP`, commit `d4dbcdde8df6faea54c39823379a3003296fec7f`. Implementation: `src/sfor_cl/methods/gorp.py` and `src/sfor_cl/training/gorp_adamw.py`. From the Adam first moment `M`, SVD stores left/right bases. Later gradients use `G_W - U(U^T G_W V)V^T`, `G_A-(G_A V)V^T`, and `G_B-U(U^T G_B)`.

## Fidelity matrix

| Item | Frozen implementation |
|---|---|
| Parameters updated | Both full Q/V base-weight matrices and their LoRA A/B factors train; this is intentionally not PEFT-parameter matched. |
| Freeze / regularizer | Other base parameters stay frozen; no loss regularizer, teacher, replay, or Fisher. |
| Optimizer / scheduler | Dedicated AdamW exposes first moments; common LR/weight decay and constant schedule. |
| Basis budget | Energy threshold 0.95, one left/right basis per target layer and completed task. |
| Capacity / inference | Model base weights and LoRA remain active; bases are training-only; no task ID. |
| Cost accounting | Full-rank vs low-rank trainable counts, SVD time/shapes/ranks/peak elements, memory, and steps are recorded. |

Differences: the paper has architecture-specific T5/LLaMA settings and update schedules. Qwen Q/V mapping is adapted. Results must disclose the much larger trainable parameter count instead of treating GORP as a matched LoRA baseline.
