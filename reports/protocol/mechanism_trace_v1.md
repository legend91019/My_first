# Standard CL Mechanism Trace v1

## Contract

- Model: Qwen3-8B Base.
- Benchmark: `official_cl_benchmark_v3`.
- Order: DBpedia -> Amazon -> Yahoo -> AG News.
- Seeds: 42, 2026, 38.
- Mechanism cells stop after Amazon; ablation cells complete all four tasks.
- Projected LoRA+BSR is excluded from all paper-facing artifacts.

## Mechanism cohort

The cohort contains Projected LoRA, SFOR, O-LoRA, diagnostic O-LoRA+WRP, and
O-LoRA+BSR. Task-2 trace points are optimizer step 0, every 10 completed steps,
and final step 625. A deterministic, stratified 512-row DBpedia probe is shared
by all methods and seeds and cannot be used for model selection.

The probe analysis seed is 1729 and its manifest binds source indices, semantic
labels, literal serialized prompts, selected-row content, and the official
asset hash. Full-vocabulary KL is evaluated only at causal-LM supervised answer
positions. Anchor logits are stored on CPU in fp16 and current logits are moved
to CPU one bounded batch at a time. Teacher-forced exact answer-token accuracy
is diagnostic; official free-generation exact match is additionally measured
at Task-2 step 0 and step 625.

The historical basis is computed from the same 256-example Task-1 training
feature collector used by the Projected family. O-LoRA-family diagnostic cells
attach the collector without using its basis to alter training. The 512-row
DBpedia test probe is therefore evaluation-only and never constructs the
training projector.

Layer quantities are aggregated from squared Frobenius norms. For layer
\(\ell\), the effective change from the Task-1 anchor is

\[
\Delta W_\ell(t)=\sum_b s_bB_{\ell,b}(t)A_{\ell,b}(t)
-\sum_b s_bB_{\ell,b}(0)A_{\ell,b}(0).
\]

The old-subspace ratio is

\[
r_{\rm old}(t)=\sqrt{\frac{\sum_\ell\|\Delta W_\ell U_{\ell,\rm old}\|_F^2}
{\sum_\ell\|\Delta W_\ell\|_F^2+\epsilon}}.
\]

## Projected/SFOR factorial

All variants retain historical A-gradient projection.

| Variant | Freeze B | WRP |
|---|:---:|:---:|
| Projected LoRA | No | No |
| Projected+WRP | No | Yes |
| Projected+Freeze-B | Yes | No |
| SFOR | Yes | Yes |

Projected LoRA and SFOR reuse their existing 8B Order-1 main cells only after
protocol and behavior signatures match. The other two rows add six cells.

The historical Projected LoRA+BSR experiment remains archived but is rejected
by the v1 recipe, cohort validator, ablation table builder, correlation loader,
and figure renderer. It is not paper evidence for this experiment package.
