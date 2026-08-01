# cl_lora fidelity audit

Verdict: **adapted with explicit omissions** from visual CL-LoRA.

## Evidence and formula

Repository provenance: `JiangpengHe/CL-LoRA`, commit `df4e74efe589ca1aa872d3843315ab6851192cf3`. Implementation: `src/sfor_cl/methods/cl_lora.py`. Q/V layers are deterministically split into general and task-specific groups; the general branch receives weighted masked-token KD gradients, while task-specific components receive an orthogonality penalty.

## Fidelity matrix

| Item | Frozen implementation |
|---|---|
| LoRA organization | Q/V-only general layers plus growing task-specific component blocks; current task-specific history freezes. |
| A/B update | General branch updates across tasks; current specific component updates, historical components freeze. |
| Regularizer / teacher | Temperature-2 masked-token KD, weight 5; specific orthogonality weight 1e-4; one teacher forward per later-task batch. |
| Optimizer / scheduler | Shared AdamW/constant protocol. |
| Capacity / inference | Specific components grow; learned general/specific mixture is active without a task-ID router. |
| Omitted official pieces | Class-prototype head, concatenated visual-feature classifier, and classifier-weight similarity reconstruction. |
| Cost accounting | Teacher forwards, component growth, history freeze, memory, and wall/GPU time are recorded. |

Differences: the omitted classifier/prototype mechanisms are method-significant in the visual code. This causal-LM variant must never be described as a full CL-LoRA reproduction.
