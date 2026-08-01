# inc_lora fidelity audit

Verdict: **adapted internal capacity-growth control**. It is not presented as a reproduction of a separate named official repository.

## Evidence and formula

Implementation: `src/sfor_cl/methods/inc_lora.py` reuses `OLoraStrategy` block allocation with orthogonality weight zero. At task `t`, prediction uses the cumulative update `sum_{j<=t} s B_j A_j`, while optimization minimizes only current-task CE.

## Fidelity matrix

| Item | Frozen implementation |
|---|---|
| LoRA blocks / A-B update | Adds a fresh rank-8 Q/V block per task; only the current A/B slices are trainable. |
| Frozen scope / regularizer | Base and all historical blocks frozen; no orthogonality, projection, teacher, replay, or Fisher. |
| Optimizer / scheduler | New AdamW over current trainable slices each stage; shared constant protocol. |
| Capacity / inference | Rank grows by 8 per task per target layer; all learned blocks are summed at inference. |
| Task ID | No task-specific selection at inference; every historical block remains active. |
| Method hyperparameters | Base block rank 8; no extra coefficient. |
| Cost accounting | Stored parameter growth and history immutability are checked per stage. |

Differences: “incremental LoRA” can also mean adapter routing or one adapter per known task. This implementation is specifically cumulative blocks without task-ID routing.
