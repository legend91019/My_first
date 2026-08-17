# MMLU General-Ability Retention Protocol / MMLU 通用能力保持协议

## Scope / 定位

This is an adapted collateral-damage evaluation after Standard CL. It is not a
continual-learning benchmark, does not replace TRACE, and is never used for
hyperparameter selection. 本实验只衡量完成连续学习后对未训练通用知识任务的附带损伤，
不作为新的 CL benchmark，也不用于选择任何训练超参数。

## Relation to O-LoRA / 与 O-LoRA 的关系

O-LoRA Section 4.1.1 describes MMLU as a zero-shot benchmark spanning 57
subjects, and Table 3 reports MMLU after the paper's Order-1 CL sequence. The
official O-LoRA repository does not include a dedicated MMLU runner. Therefore
this experiment is reported as an **adapted MMLU collateral-damage evaluation**,
not a literal reproduction of the paper's LLaMA/Alpaca evaluation.

Differences are explicit: the model is Qwen3-8B Base, answers are selected by
deterministic A/B/C/D conditional log probability, and only existing final
Standard-CL checkpoints are evaluated. No training is performed.

## Frozen Contract / 冻结设置

- Dataset: official Hendrycks MMLU archive, test split only, 57 subjects.
- Source archive: `https://people.eecs.berkeley.edu/~hendrycks/data.tar`.
- Source repository commit: `4450500f923c49f1fb1dd3d99108a0bd9717b660`.
- Model: Qwen3-8B Base.
- CL state: final checkpoint after all four tasks in Order-1.
- Initial reference: Qwen3-8B Base evaluated once before CL.
- Methods in the first batch: Seq-LoRA, O-LoRA, Projected LoRA, SFOR.
- Seeds: 42, 2026, 38.
- Prompt: zero-shot subject header, question, four labeled choices, `Answer:`.
- Scoring: conditional log probability of the single-token continuations
  ` A`, ` B`, ` C`, and ` D`; no free generation and no few-shot examples.
- Primary metric: micro accuracy over all 14,042 test rows. Per-subject accuracy
  and macro subject accuracy are retained for audit.
- Aggregation: three-seed mean and population standard deviation; Base has no
  artificial seed variance.
- Namespace: `mmlu_general_ability_v1`.

O-LoRA checkpoints contain cumulative rank-32 A/B matrices although the saved
PEFT config retains the initial rank 8. The evaluator treats tensor shapes as
authoritative and preserves the training-time scaling `alpha/r = 32/8 = 4`,
constructing the inference adapter with rank 32 and effective alpha 128. This
activates all accumulated O-LoRA blocks without selecting a task adapter.

## Deferred Rows / 延后方法

`olora_bsr` and `projected_lora_bsr` will be added with the same three-seed
Order-1 protocol after their main-experiment final checkpoints are complete.
They do not block the first 12 checkpoint evaluations.
