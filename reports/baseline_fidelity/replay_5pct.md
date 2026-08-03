# replay_5pct fidelity audit

Verdict: **adapted; behavioral and implementation gate passed, with 1/76,000 free-generation invalid outputs reported**. The replay mechanism is explicit and budget-audited, but replay is a family of baselines rather than one uniquely specified official implementation.

## Evidence and formula

Implementation: `src/sfor_cl/methods/replay.py` and `src/sfor_cl/training/replay_dataset.py`. It minimizes CE on each current-task epoch after replacing exactly `round(0.05 * N_t)` current examples with reservoir samples from earlier tasks. Reservoir sampling is seeded and has capacity 500.

## Fidelity matrix

| Item | Frozen implementation |
|---|---|
| LoRA blocks / A-B update | One shared rank-8 Q/V adapter; both factors update on current and replay examples. |
| Frozen scope / regularizer | Base frozen; no historical adapter blocks and no explicit regularizer. |
| Optimizer / scheduler | Same AdamW/constant shared protocol as SeqLoRA. |
| Replay budget | 5% replacement per later task, reservoir capacity 500, seed equals cell seed; no test/dev rows enter memory. |
| Teacher / Fisher | None. |
| Capacity / inference | Constant adapter plus at most 500 tokenized training records; replay memory is not used at inference. |
| Task ID | Stored only as replay provenance; no task-conditioned routing at inference. |
| Cost accounting | The stage audit checks the exact replacement count and records memory/cell costs; no auxiliary forward. |

Differences: some papers concatenate replay data, use class-balanced buffers, or define 5% of all historical data. This implementation uses fixed replacement, so it must be labeled `Replay-5% (reservoir replacement)`. The Qwen3-4B/Order-1/seed-42 v3 cell passed with replacement budgets `0/250/500/200`, a final 500-record reservoir after 29,000 seen training rows, 29,000 training examples, 3,625 optimizer steps, zero auxiliary forwards, and constant 2,949,120-parameter adapter capacity. Its four-stage matrix gives `AA=0.813158`, `LA=0.821086`, `BWT=-0.010570`, and `FM=0.010570`. One verbose AG News continuation among 76,000 free-generation predictions was invalid and counted wrong. All 2,888 scanned adapter, optimizer, and runtime tensors were finite. The canonical 38-file run-tree checksum is `9cbe7475278598493ea47d8042c4e68708d67ccf25dc2d63f3a5367e7c002c2d`. Run: `/home/znsoft/my_first_formal_repo_faithful_v1/runs/faithful_standard_cl_v3/faithful_standard_cl_v3-s42-03e161f36a`; log: `/home/znsoft/my_first_formal_repo_faithful_v1/logs/faithful_standard_cl_v3/replay_5pct_qwen3_4b_order1_seed42_20260803T100757+0800.log`.
