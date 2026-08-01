# projected_lora fidelity audit

Verdict: **adapted internal ablation**. It is the historical-feature projection baseline without BSR; it is not SFOR and has no separate official paper repository.

## Evidence and formula

Implementation: `src/sfor_cl/methods/base_svd.py`, `src/sfor_cl/methods/sfor.py`, and `src/sfor_cl/subspaces/features.py`. Historical layer inputs form `X`; SVD selects a retained core `U` by energy tau, and later A gradients are right-projected with the complementary projector `P = I-UU^T`: `grad_A <- grad_A P`.

## Fidelity matrix

| Item | Frozen implementation |
|---|---|
| LoRA blocks / A-B update | One shared rank-8 Q/V adapter; A gradient is projected after Task 1, B remains trainable. |
| Frozen scope / regularizer | Base frozen; no historical block bank and no explicit loss penalty or WRP repair. |
| Feature budget | Up to 256 non-padding layer inputs per task/layer, accumulated across history; SVD uses float64. |
| Optimizer / scheduler | Shared AdamW/constant protocol. |
| Capacity / inference | Constant adapter; projectors exist only for later training and no task ID is used. |
| Hyperparameters | tau 0.93, k_min 4, max_k 20; validation-only if changed. |
| Cost accounting | Feature-collection forwards are the normal training forwards; SVD time, matrix shapes/ranks, and peak elements are recorded. |

Differences: unlike SFOR, B is not frozen and updates are not repaired after AdamW. Therefore `projected_lora` must not be counted as “Projected LoRA + BSR” or as a second SFOR result.
