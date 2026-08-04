# gorp fidelity audit

Verdict: **fail; the current LLM row is structurally different from the official
LLaMA implementation and requires a rewrite before any main-table run**.

## Evidence and formula

Paper/repository: GORP, `Wcxwcxw/GORP`, commit
`d4dbcdde8df6faea54c39823379a3003296fec7f`. Current implementation:
`src/sfor_cl/methods/gorp.py` and `src/sfor_cl/training/gorp_adamw.py`.

The official LLaMA scripts place rank-8 LoRA on Q/V but pass
`.*mlp.gate_proj.*` as the full-rank GaLore target
(`scripts_llama/run_llama.sh` and `scripts_llama/order_1.sh`). After each task,
`UIETrainer.get_grad_matrix_from_grad` extracts Adam first moments for
`loranew_A` and `mlp.gate_proj`, stores left singular bases in
`adapter/rep_mats.pkl`, and the next task reloads those bases. The custom PEFT
save path concatenates the completed `loranew_A/B` block into the historical
`lora_A/B`; loading the adapter allocates a fresh `loranew_A/B`. Inference uses
the concatenated historical block plus the current block.

The current adaptation instead trains every Q/V base matrix together with one
ordinary LoRA A/B pair, derives both left and right bases from Q/V Adam first
moments, and applies `G_W - U(U^T G_W V)V^T`, `G_A-(G_A V)V^T`, and
`G_B-U(U^T G_B)`. It has no official `mlp.gate_proj` GaLore group and no
`lora_A/B` plus `loranew_A/B` growth lifecycle.

## Fidelity matrix

| Item | Frozen implementation |
|---|---|
| Parameters updated | Official LLaMA: fresh Q/V `loranew_A/B` plus full-rank `mlp.gate_proj`; current row: full Q/V base weights plus ordinary Q/V LoRA A/B. |
| Freeze / regularizer | Official historical Q/V LoRA blocks are frozen after concatenation. The current row keeps one ordinary Q/V A/B pair trainable across tasks. |
| Optimizer / scheduler | Both use Adam-family first moments, but the official optimizer has separate LoRA and GaLore groups and a distinct `galore_lr`; the current row applies the shared LR to all parameters. |
| Basis budget | Official code accumulates left bases to 0.9 energy in `rep_mats.pkl`; current validation selected 0.95 and stores independent left/right Q/V bases. |
| Capacity / inference | Official Q/V LoRA rank grows by one block per task and is preserved in the adapter checkpoint. The current LoRA rank is fixed and full Q/V base weights carry history. |
| Cost accounting | The observed current row exposes 471,859,200 trainable full-rank Q/V parameters, confirming that it is not the official LLaMA parameterization. |

## Gate evidence and disposition

The selected validation candidate produced AA `0.479375`, with `1644 / 7900`
invalid outputs overall and `1031 / 2900` at the final stage. Its stage matrix
was `[0.992]`, `[0.985, 0.602]`, `[0.389, 0.488, 0.728]`, and
`[0.074, 0.486, 0.450, 0.9075]`. These outputs are retained as diagnostic
evidence only; tuning the energy threshold cannot repair the structural
mismatch.

Do not schedule GORP main cells. A faithful Qwen adaptation must first add the
official historical/new LoRA block lifecycle, map the official full-rank
`mlp.gate_proj` group to Qwen without changing the declared method, reproduce
the one-sided first-moment projection and accumulated `rep_mats` semantics,
and add lifecycle/parameter-set/checkpoint tests before rerunning the
single-cell gate.
