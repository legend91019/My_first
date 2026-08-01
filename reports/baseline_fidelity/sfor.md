# sfor fidelity audit

Verdict: **pass for the frozen method definition; empirical single-cell gate pending**.

## Evidence and formula

SFOR is defined in this project as exactly `Projected LoRA + BSR`, instantiated by `BsrStrategy(BaseSvdStrategy(), mode="shared")` in `src/sfor_cl/methods/registry.py`. Historical features define `P=I-UU^T`; after Task 1, `B` freezes, `grad_A <- grad_A P`, and post-AdamW repair enforces `A_new = A_old + (A_raw-A_old)P`.

## Fidelity matrix

| Item | Frozen implementation |
|---|---|
| LoRA blocks / A-B update | One shared rank-8 Q/V adapter. Task 1 updates A/B; later tasks update only A in the safe subspace. |
| Freeze / regularizer | B is bitwise frozen after Task 1; no separate loss term. WRP closes optimizer-state drift after every step. |
| Feature budget | Historical non-padding layer inputs, 256/task/layer; tau 0.93, k_min 4, max_k 20. |
| Optimizer / scheduler | Shared AdamW/constant protocol. |
| Teacher / Fisher / replay | None. |
| Capacity / inference | Constant adapter capacity; projectors are training-only; no task ID. |
| Cost accounting | Feature SVD diagnostics, WRP pre/post violation, frozen-B check, steps, parameters, memory, and wall time are recorded. |

Counting rule: no separate `projected_lora_bsr` row is allowed. That composition is SFOR, so reporting both would double-count one method.
