# gorp fidelity audit

Verdict: **adapted implementation repaired; validation and single-cell gates
remain required before any main-table run**.

## Evidence and formula

Paper/repository: GORP, `Wcxwcxw/GORP`, commit
`d4dbcdde8df6faea54c39823379a3003296fec7f`; local read-only checkout:
`D:/Desktop/Research/my_first/my_first_research/officially_benchmark/GORP`.
Current implementation: `src/sfor_cl/methods/gorp.py` and
`src/sfor_cl/training/gorp_adamw.py`.

The official LLaMA scripts place rank-8 LoRA on Q/V but pass
`.*mlp.gate_proj.*` as the full-rank GaLore target
(`scripts_llama/run_llama.sh` and `scripts_llama/order_1.sh`). After each task,
`UIETrainer.get_grad_matrix_from_grad` extracts Adam first moments for
`loranew_A` and `mlp.gate_proj`, stores left singular bases in
`adapter/rep_mats.pkl`, and the next task reloads those bases. The custom PEFT
save path concatenates the completed `loranew_A/B` block into the historical
`lora_A/B`; loading the adapter allocates a fresh `loranew_A/B`. Inference uses
the concatenated historical block plus the current block.

The repaired adaptation freezes Q/V base weights, grows Q/V LoRA by one
rank-8 task block, treats the active block as the local `loranew_A/B`
equivalent, and uses all completed blocks at inference without a task-ID
router. `mlp.gate_proj` weights form the full-rank GaLore target group with
the official LLaMA `galore_lr=1e-06` recorded as method-specific optimizer
metadata rather than silently changing the shared protocol LR. Adam first
moments are extracted for current `loranew_A` and `gate_proj`, converted to
one-sided left SVD bases, accumulated in `rep_mats`, and restored through the
method checkpoint state.

## Fidelity matrix

| Item | Frozen implementation |
|---|---|
| Parameters updated | Official LLaMA: fresh Q/V `loranew_A/B` plus full-rank `mlp.gate_proj`; repaired row: current Q/V block A/B plus full-rank `mlp.gate_proj`, with Q/V base frozen. |
| Freeze / regularizer | Historical Q/V LoRA blocks are frozen by gradient hooks and audited bitwise; only the current block remains trainable. |
| Optimizer / scheduler | Separate groups identify `qv_loranew_B`, projected `qv_loranew_A`, and projected `gate_proj`; the shared scheduler is retained and the official `galore_lr` conflict is explicit. |
| Basis budget | One-sided left bases are selected by energy and accumulated in `rep_mats`; the old independent left/right Q/V basis path is no longer used by the strategy. |
| Capacity / inference | Q/V rank grows by one block per task, so four tasks produce cumulative rank 32 at the protocol rank. All completed blocks are active during free generation. |
| Cost accounting | Resource records now separate historical LoRA rank, current LoRA rank, full-rank `gate_proj` parameters, `rep_mats` bytes, SVD shapes, and selected ranks. |

## Gate evidence and disposition

The selected validation candidate produced AA `0.479375`, with `1644 / 7900`
invalid outputs overall and `1031 / 2900` at the final stage. Its stage matrix
was `[0.992]`, `[0.985, 0.602]`, `[0.389, 0.488, 0.728]`, and
`[0.074, 0.486, 0.450, 0.9075]`. These outputs are retained as diagnostic
evidence only; tuning the energy threshold cannot repair the structural
mismatch.

The earlier selected validation outputs remain blocked diagnostic evidence
only. New affected-method validation must be run from a fresh deployment and
selection namespace before this repaired row can be considered for a single-cell
gate or any main-table lock.
