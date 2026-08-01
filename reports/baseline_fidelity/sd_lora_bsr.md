# sd_lora_bsr fidelity audit

Verdict: **adapted internal composition** of the causal-LM SD-LoRA adaptation and task-block BSR.

## Evidence and formula

SD-LoRA provenance: `WuYichen-97/SD-Lora-CL`, commit `8bacded6eb44786db071f66fb90a87dd660d94ea`. The registry instantiates `BsrStrategy(SdLoraStrategy(), mode="task_block")`. BSR constrains and repairs only the current A slice; the SD gate/block mixture remains the inference function.

## Fidelity matrix

| Item | Frozen implementation |
|---|---|
| LoRA blocks / A-B update | Fresh rank-8 Q/V block and current gate/task; historical blocks and promoted gates freeze. |
| Regularizer / BSR | No loss regularizer; historical-feature projection plus WRP on current A. Historical B slices/gates are checked immutable. |
| Optimizer / scheduler | Shared AdamW/constant protocol. |
| Feature budget | 256 historical inputs/task/layer; tau 0.93, k_min 4, max_k 20. |
| Capacity / inference | Linear blocks/gates; all active without task ID. Projectors are training-only. |
| Teacher / replay / Fisher | None. |
| Cost accounting | Gate promotion state, history freeze, SVD/WRP, capacity, memory, steps, and wall time are recorded. |

Differences: both the visual-to-LLM SD-LoRA mapping and the added BSR constraint are adaptations. This is not an official SD-LoRA configuration or score.
