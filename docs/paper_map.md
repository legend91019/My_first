# Paper Artifact Map

All entries below are experiment definitions, not stored results. Run cells are
expanded with seeds 42, 2026, and 38 unless the artifact is deterministic.

| Recipe | Paper artifacts | Primary axes |
| --- | --- | --- |
| `classification_scale_depth` | Tables 1, 3-6; Figure 3 | 3B/7B, methods, 1/3 epochs |
| `trace_scale_depth` | Tables 2, 7-9 | 3B/7B, methods, 1/3 epochs |
| `micro_dynamics` | Figure 2 | 3B/7B, O-LoRA/SFOR/Mature SFOR |
| `component_ablation` | Table 12 | gradient projection, B freeze, WRP, adaptive/SOBE |
| `classification_orders` | Tables 10-11 | three paper task orders, 1/3 epochs |
| `trace_orders` | Tables 13-19 | original, rotated, and reverse orders |
| `orthogonal_budget` | Figure 6 | forward/reverse; k=2,5,10,15,20 |
| `long_horizon_15` | Figures 4-5 | 15 classification tasks |
| `extreme_scale_probes` | Figures 7-8 | Qwen2.5 32B and 1.5B |
| `lora_rank_ablation` | Figure 9 | ranks 8, 64, 128 |
| `sd_lora_comparison` | Appendix E | four settings on 3B and 7B |
| `framework_diagram` | Figure 1 | maintained diagram specification |

`python -m sfor_cl.cli reproduce experiment=paper/all --dry-run` prints every
resolved run cell. `--verify-only` checks artifact coverage without importing
the machine-learning stack or downloading assets.
