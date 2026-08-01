# olora_bsr fidelity audit

Verdict: **adapted internal composition**; not an official O-LoRA result.

## Evidence and formula

Host evidence is O-LoRA commit `07117e1fc4a5f5ad9308a815a42cee8f46502dc8`. The project composes `BsrStrategy(OLoraStrategy(), mode="task_block")`. It retains O-LoRA's block growth and A-orthogonality penalty, while BSR projects/repairs the current A block using historical-feature `P`.

## Fidelity matrix

| Item | Frozen implementation |
|---|---|
| LoRA blocks / A-B update | Fresh rank-8 Q/V block/task; current A/B follow O-LoRA host updates, historical blocks freeze. |
| Regularizer / BSR | O-LoRA L1 A-orthogonality plus current-block gradient projection and WRP. |
| Feature budget | 256 historical inputs/task/layer; tau 0.93, k_min 4, max_k 20. |
| Optimizer / scheduler | Shared AdamW/constant protocol. |
| Teacher / replay / Fisher | None. |
| Capacity / inference | Rank grows by 8/task; all blocks active, no task-ID router. |
| Cost accounting | Orthogonality behavior, block freeze, SVD, WRP, capacity, memory, and time are audited. |

Differences: BSR is not in the O-LoRA paper/repository. This row must be named `O-LoRA + BSR`, not O-LoRA, and cannot serve as the official reference anchor.
