# Clean O-LoRA Component Cohort v1

## Scope

This is a new, isolated cohort. It does not reuse the old
`mechanism_trace_v1` `olora_wrp_only` parquet files, the old
`olora_ablation_v2/v3` namespace, or legacy `olora_bsr`/`bod_olora` results as
clean-component evidence. Those assets remain archival and are not deleted.

This GPU queue contains only the two requested intermediate variants:

| Method | O-LoRA orthogonality | Effective-update drift loss | Post-step WRP | A-gradient projection | Task-start A retraction |
| --- | :---: | :---: | :---: | :---: | :---: |
| `olora_hard_only` | yes | no | yes | yes | yes |
| `olora_effective_only` | yes | yes | no | no | no |

`olora_hard_only` is the legacy hard-protection package isolated from the
effective-update loss. `olora_effective_only` is the complementary soft-loss
variant. `olora`, `olora_wrp_only`, `olora_bsr_clean`, and `bod_olora` are not
scheduled in this queue; their existing results and definitions remain separate.

## Shared Protocol

- Model: Qwen3-8B Base.
- Benchmark: `official_cl_benchmark_v3`.
- Order-1: DBpedia -> Amazon -> Yahoo -> AG News.
- Seeds: 42, 2026, 38.
- Rank 8, alpha 32, dropout 0.1, Q/V targets.
- One epoch, micro batch 1, gradient accumulation 8.
- AdamW, learning rate 1e-4, weight decay 0, constant scheduler, no warmup.
- Maximum input length 512; evaluation batch 4; maximum generation length 50.
- Literal O-LoRA prompt, official semantic labels, free greedy generation, and
  normalized exact match. Invalid outputs count as errors.

## Mechanism Trace Recipe

`olora_component_trace_v1` contains 6 cells (2 methods x 3 seeds) and stops
after Task 2 (`DBpedia -> Amazon`). Task 2 records step 0, every 10 completed
optimizer steps, and the final step. It uses the existing deterministic 512-row
stratified probe contract, analysis seed 1729, CPU anchor logits, one bounded
probe batch, and the Task-1 training feature collector only for diagnostics.

## Full Ablation Recipe

`olora_component_ablation_v1` contains 6 cells (2 methods x 3 seeds) and runs
all four official tasks. It uses the same training and probe settings; its
standard CL outputs are the component-ablation metrics, while the Task-2 trace
rows provide mechanism attribution. Neither recipe enters the 270-cell main
grid or may be merged with historical namespaces.
