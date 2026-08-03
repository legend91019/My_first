# lwf fidelity audit

Verdict: **adapted; v3 implementation/protocol gate passed, with 0.4368% invalid outputs and a final-task class-prefix collapse reported** from Learning without Forgetting to causal-LM token prediction.

## Evidence and formula

Implementation: `src/sfor_cl/methods/lwf.py`; runner teacher path in `src/sfor_cl/training/runner.py`. For tasks after the first, `L = L_CE + lambda T^2 KL(p_teacher/T || p_student/T)` over non-ignored answer tokens. Defaults are `T=2`, `lambda=1`.

## Fidelity matrix

| Item | Frozen implementation |
|---|---|
| LoRA blocks / A-B update | One shared Q/V adapter; A and B update. |
| Teacher / freeze | A detached snapshot of all trainable parameters is captured at each task boundary and evaluated functionally in eval mode. |
| Regularizer | Masked token-level KL, not image-class logits; CE and KD are accumulated with the same gradient divisor. |
| Optimizer / scheduler | Shared AdamW/constant protocol. |
| Replay / Fisher | None. One extra teacher forward per training microbatch after Task 1. |
| Capacity / inference | Constant deployed adapter; one trainable-parameter snapshot is needed only while training the next task. |
| Task ID | No inference task ID or router. |
| Hyperparameters / cost | Temperature and weight are method-specific and locked before main runs; auxiliary forwards plus per-stage raw KL, weighted KL, total loss, and weighted-KL/CE are recorded in the protocol manifest. |

Differences: the original LwF classification objective distills old class outputs. This LLM adaptation distills only supervised answer-token positions and is not an exact reproduction of the vision loss. The Qwen3-4B/Order-1/seed-42 v3 cell used `T=2`, weight 1, exactly `0/5000/10000/4000` teacher forwards, 29,000 training examples, and 3,625 optimizer steps. Every stage satisfied `total = CE + weighted KL`; all 3,320 scanned adapter, optimizer, and runtime tensors were finite. Its matrix gives `AA=0.788980`, `LA=0.792500`, `BWT=-0.004693`, and `FM=0.004912`. It produced 332/76,000 invalid outputs (0.4368%) and 315/30,400 in the final matrix (1.0362%), all counted wrong. The concentration is behaviorally meaningful: 298 final AG News outputs were the prefix `Science` rather than the official full option `Science or Technology`. This is a method-specific free-generation class-prefix collapse, not parser or label/reference leakage, and no decoding constraint was introduced to hide it. The canonical 38-file run-tree checksum is `776233a289290bd914c3944c8e6575bbba85400b40d467bc4a761343b43113fe`. Run: `/home/znsoft/my_first_formal_repo_faithful_v1/runs/faithful_standard_cl_v3/faithful_standard_cl_v3-s42-cc56595c2e`; log: `/home/znsoft/my_first_formal_repo_faithful_v1/logs/faithful_standard_cl_v3/lwf_qwen3_4b_order1_seed42_20260803T114639+0800.log`.
