# cl_lora fidelity audit

Verdict: **adapted with explicit omissions** from visual CL-LoRA.

## Evidence and formula

Repository provenance: `JiangpengHe/CL-LoRA`, commit
`df4e74efe589ca1aa872d3843315ab6851192cf3`; local read-only checkout:
`D:/Desktop/Research/my_first/my_first_research/officially_benchmark/CL-LoRA`.
Implementation: `src/sfor_cl/methods/cl_lora.py`. Q/V layers are
deterministically split into general and task-specific groups. The official
visual code organizes general/specific ViT adapter positions, computes
classifier/prototype features, reconstructs classifier weights with softmaxed
similarities, and distills visual logits/features through `forward_kd`. In the
causal-LM adaptation, the teacher snapshot is taken before allocating the next
random task block, task-specific history is frozen, and later-task
distillation is moved from vocabulary-token KL to answer-token hidden-state
MSE to avoid cross-task label-token interference.

## Fidelity matrix

| Item | Frozen implementation |
|---|---|
| LoRA organization | Q/V-only general layers plus growing task-specific component blocks; current task-specific history freezes. |
| A/B update | General branch updates across tasks; current specific component updates, historical components freeze. |
| Regularizer / teacher | Temperature field retained for config compatibility; feature-level answer-token hidden MSE, weight 5; specific orthogonality weight 1e-4; one teacher forward per later-task batch. |
| Optimizer / scheduler | Shared AdamW/constant protocol. |
| Capacity / inference | Specific components grow; normalized softmax component weights are active without a task-ID router, preventing output magnitude from growing linearly with task count. |
| Omitted official pieces | Class-prototype head, concatenated visual-feature classifier, and classifier-weight similarity reconstruction. |
| Cost accounting | Teacher forwards, component growth, history freeze, memory, and wall/GPU time are recorded. |

Differences: the omitted classifier/prototype mechanisms are method-significant
in the visual code. This causal-LM variant remains an adaptation, not a full
CL-LoRA reproduction. It must be blocked again if affected validation still
shows systemic cross-task labels, non-finite tensors, teacher leakage, or
history drift.
