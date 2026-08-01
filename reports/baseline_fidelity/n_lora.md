# n_lora fidelity audit

Verdict: **adapted** causal-LM implementation.

## Evidence and formula

Repository provenance: `PKU-YuanGroup/N-LoRA`, commit `7301afe5f0e3ef68461fda4b0d103dd83b2b6277`. Implementation: `src/sfor_cl/methods/n_lora.py`. The current block adds `lambda ||B_t A_t||_1` to CE, applying sparsity to the effective low-rank update rather than separately to its gauge-dependent factors.

## Fidelity matrix

| Item | Frozen implementation |
|---|---|
| LoRA blocks / A-B update | Fresh rank-8 Q/V block per task; current A/B update and prior blocks freeze. |
| Regularizer | Effective-update L1 with default weight 1e-5, applied including Task 1. |
| Optimizer / scheduler | Shared AdamW/constant protocol. |
| Teacher / Fisher / replay | None. |
| Capacity / inference | Linear rank growth; all blocks active without task ID. |
| Method hyperparameters | `n_lora_l1_weight`; any selection must use the common validation budget. |
| Cost accounting | No auxiliary forward; regularizer is an additional matrix-product cost and capacity/history are audited. |

Differences: the source method was not designed around this exact Qwen CL prompt/data contract. This report claims a formula-preserving LLM adaptation, not reproduction of its original absolute numbers.
