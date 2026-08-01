# inflora fidelity audit

Verdict: **adapted** from visual InfLoRA; not a complete reproduction of the original vision system.

## Evidence and formula

Repository provenance: `liangyanshuo/InfLoRA`, commit `e08b00edd54f2f10cf2f9826eae7d44fdcb6354b`. Implementation: `src/sfor_cl/methods/inflora.py` and `src/sfor_cl/subspaces/dual_gpm.py`. It builds dual-GPM feature subspaces from Q/V layer inputs and constrains the current task block against accumulated directions with task-dependent energy thresholds.

## Fidelity matrix

| Item | Frozen implementation |
|---|---|
| LoRA blocks / A-B update | Fresh rank-8 block/task; current factors train, historical blocks freeze. |
| Feature/projection | Separate pre/post task feature passes, up to 256 samples; dual-GPM thresholds interpolate 0.95 to 0.97. |
| Optimizer / scheduler | Shared AdamW/constant protocol. |
| Teacher / Fisher / replay | None. Extra feature forwards are counted. |
| Capacity / inference | Linear block growth; all blocks active, no task router. GPM bases are training-only state. |
| Task ID | Training stage index determines thresholds; inference does not require task ID. |
| Cost accounting | Feature passes, SVD count/shapes/ranks/time, trainable/stored parameters, and memory are recorded. |

Differences: the official implementation uses visual features/classification structure. Qwen token activations and generative CE materially change the feature distribution and objective; verdict therefore remains adapted even if behavioral tests pass.
