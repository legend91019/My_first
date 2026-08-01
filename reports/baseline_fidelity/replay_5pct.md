# replay_5pct fidelity audit

Verdict: **adapted**. The replay mechanism is explicit and budget-audited, but replay is a family of baselines rather than one uniquely specified official implementation.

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

Differences: some papers concatenate replay data, use class-balanced buffers, or define 5% of all historical data. This implementation uses fixed replacement, so it must be labeled `Replay-5% (reservoir replacement)`.
