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

## 2026-08-07 affected-validation gate

Deployment `faithful_v2` candidate 0 (`cl_lora_kd_weight=1.0`) remained
blocked: validation AA was `0.1325`, BWT was `-0.771333`, and stage-4
illegal-label rates reached DBpedia `1000/1000`, Amazon `500/500`, and Yahoo
`1000/1000`. The raw free generations degenerated into repeated label/prompt
fragments such as `Science...` and `Sports...`, so the remaining CL-LoRA
validation candidates and all single-cell runs were stopped under the
predeclared gate.

The follow-up root cause was teacher contamination after task expansion. The
teacher snapshot was captured before allocating the next task block, but
`functional_call(..., strict=False)` evaluated the snapshot through the expanded
specific-component topology. The newly inserted current component changed the
specific mixture, so the teacher no longer represented the previous task
function even before the current block learned. The repair adds a CL-LoRA
teacher scope that ignores the current specific component during teacher
forwards; regression
`test_cl_lora_teacher_forward_matches_previous_function_after_expansion`
verifies the teacher output equals the previous-task function after expansion.

Deployment `faithful_v3` candidate 0 improved after that fix (`AA=0.460625`;
stage 3 had zero illegal labels), but stage 4 still failed the expansion gate:
DBpedia `351/1000`, Amazon `398/500`, and Yahoo `195/1000` invalid outputs.
The second root cause was that hidden-state KD gradients were applied only to
general-branch B matrices. The current specific block and component gates,
which can perturb all old-task prompts because no task-ID router is used, were
updated only by current-task CE. The follow-up repair applies hidden-feature KD
gradients to every trainable CL-LoRA parameter while preserving row-weighted
general-B gradients; regression
`test_cl_lora_hidden_distillation_updates_current_specific_component` verifies
that the current specific block receives KD gradient.
