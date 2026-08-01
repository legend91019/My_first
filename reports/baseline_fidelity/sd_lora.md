# sd_lora fidelity audit

Verdict: **adapted** from the visual SD-LoRA implementation to causal-LM Q/V adapters.

## Evidence and formula

Repository provenance: `WuYichen-97/SD-Lora-CL`, commit `8bacded6eb44786db071f66fb90a87dd660d94ea`. Implementation: `src/sfor_cl/methods/sd_lora.py` and `src/sfor_cl/models/block_mixture.py`. Inference sums historical normalized directions gated by frozen magnitudes plus the current gated block; task-boundary promotion absorbs current direction norm into its frozen gate.

## Fidelity matrix

| Item | Frozen implementation |
|---|---|
| LoRA blocks / A-B update | Fresh rank-8 Q/V block/task; current A/B and scalar gate train, prior blocks/gates freeze. |
| Regularizer / freeze | No added loss; history immutability is asserted. Promotion preserves the pre/post function by moving norm into the gate. |
| Optimizer / scheduler | Shared AdamW/constant protocol; current gate is part of trainable state. |
| Teacher / Fisher / replay | None. |
| Capacity / inference | Adapter rank and one gate per task grow linearly; all blocks are active at inference. |
| Task ID | No task-ID routing. |
| Hyperparameters / cost | Initial gate 0.8; block/gate state, parameters, steps, memory, and wall time are audited. |

Differences: the official visual backbone, classifier, and feature geometry are absent. This is an LLM adaptation of the block/gate mechanism and cannot be called an exact visual reproduction.
