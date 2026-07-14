# Reproduction Protocol

## Status Levels

| Level | Meaning | Current repository evidence |
| --- | --- | --- |
| Coverage complete | Every numbered artifact has declared run cells | Verified by `paper/all --verify-only` |
| Functionally reproduced | Every cell finishes and produces valid artifacts | Requires execution on the target GPU environment |
| Numerically reproduced | Three-seed aggregates meet declared tolerances and qualitative conclusions | Requires completed standardized runs |

Do not report a stronger level when only a weaker one has been verified.

## Fixed Protocol

- Training seeds: 42, 2026, 38
- Dataset split seed: 42
- Classification budget: 2,000 train / 500 test per task
- TRACE budget: 2,000 train / 250 test per task
- LoRA: rank 8, alpha 16, dropout 0.05, q_proj/v_proj, no bias
- AdamW: learning rate 1e-4, betas (0.9, 0.999), epsilon 1e-8,
  weight decay 0
- Effective batch size: 8
- Scheduler length: optimizer steps after gradient accumulation
- Mature-SFOR rank cap: 13

LLaMA-2-7B uses tau 0.93, k_min 4, max_k 20, growth step 1.
Qwen2.5-3B uses tau 0.95, k_min 4, max_k 32, growth step 2. The
five-task trajectories are therefore bounded examples `8,9,10,11,12` and
`8,10,12,13,13`; 13 is the cap, not a required common final rank.

## Workflow

1. Create and record the Python/CUDA environment.
2. Download models with `model/download.py`; commit hashes and file checksums
   are frozen in the ignored local lock.
3. Prepare datasets with `data/download.py`; fingerprints, row indices, row
   counts, split seed, and formatter version are frozen.
4. Run `paper/all --dry-run` and schedule the emitted commands.
5. Resume only from runs whose config and asset-lock hashes match exactly.
6. Evaluate every stage on every learned task and retain raw predictions.
7. Verify expected cell IDs before aggregating the three seeds.
8. Generate CSV/LaTeX tables and PDF/PNG figures from the new run tree.

## Hardware and Storage

Actual requirements depend on precision, checkpoint policy, and device map.
Plan for tens of gigabytes for 1.5B/3B/7B experiments and substantially more
for 32B, plus adapter checkpoints and raw generations for 559 cells. The 32B
recipe normally needs multiple high-memory GPUs or a separately validated
quantized configuration. Quantized results must be reported as a protocol
variant, not silently mixed with full-precision cells.

## Verified Locally

The repository acceptance run verifies configuration validation, the full
paper grid, asset-lock corruption detection, deterministic data selection,
projector/WRP/SOBE invariants, rank trajectories, baseline registration,
optimizer hook ordering, metrics, run provenance, strict aggregation, and
actual PDF/PNG rendering for Figures 1-9 using synthetic standardized rows.

Large-model training, CUDA mixed precision, complete paper-cell execution, and
numerical comparison are hardware-deferred. A failed or unexecuted GPU cell is
reported as missing; it is never replaced by a paper number or old CSV value.

