# ewc fidelity audit

Verdict: **adapted; v3 implementation/protocol gate passed, with 0.0013% free-generation invalid outputs reported**. This adaptation applies EWC to LoRA parameters in a causal LM.

## Evidence and formula

Implementation: `src/sfor_cl/methods/ewc.py` and `estimate_diagonal_fisher` in `src/sfor_cl/training/runner.py`. After task `k`, the empirical diagonal Fisher is `F_i = mean_n (d L_n / d theta_i)^2`; later loss adds `(lambda/2) sum_k sum_i F_i^k (theta_i-theta_i^k)^2`.

## Fidelity matrix

| Item | Frozen implementation |
|---|---|
| LoRA blocks / A-B update | One shared Q/V adapter; A and B update. EWC tracks only parameters that are trainable under the common PEFT model. |
| Fisher / freeze | Exactly 100 training examples after each stage, model in eval mode, per-example gradients; means/Fisher stored on CPU. |
| Regularizer | Sum over all previous task states; default lambda 1000. |
| Optimizer / scheduler | Shared AdamW/constant protocol. |
| Teacher / replay | None; Fisher estimation adds 100 single-example forwards/backwards per task. |
| Capacity / inference | Constant adapter; Fisher and means grow linearly with tasks during training and are not needed for prediction. |
| Task ID | No inference task ID. |
| Cost accounting | Fisher sample count is asserted and stored separately from the auxiliary-forward field. |

Differences: this is online sequential accumulation of per-task diagonal penalties on LoRA parameters, not full-model EWC. Lambda must be selected on shared validation data, never the test set. The Qwen3-4B/Order-1/seed-42 v3 cell used the frozen `lambda=1000` and exactly `100/100/100/100` Fisher examples. It trained on 29,000 examples for 3,625 optimizer steps and kept the deployed adapter capacity constant at 2,949,120 parameters. The CPU float32 mean-plus-Fisher state grew by 23,592,960 bytes per task to 94,371,840 bytes after Task 4. Endpoint lambda-weighted penalties over prior states were `0.006159`, `0.021273`, and `0.029368` after Tasks 2/3/4, so the regularizer path was finite and nonzero. All 5,184 scanned adapter, optimizer, Fisher, and runtime arrays were finite, every Fisher entry was nonnegative, and all historical invariants passed. Its matrix gives `AA=0.812039`, `LA=0.818750`, `BWT=-0.008947`, and `FM=0.008947`. One of 76,000 free-generation predictions was invalid (0.0013%): `Law & Legal` for Yahoo, outside the official Options, and it was counted wrong. The canonical 38-file run-tree checksum is `775252fbc10d05875a243fb4e37f8b5e9518191b322ab41bb40758bf794c5b2b`. Run: `/home/znsoft/my_first_formal_repo_faithful_v1/runs/faithful_standard_cl_v3/faithful_standard_cl_v3-s42-8f1826d3dc`; log: `/home/znsoft/my_first_formal_repo_faithful_v1/logs/faithful_standard_cl_v3/ewc_qwen3_4b_order1_seed42_20260803T134029+0800.log`.
