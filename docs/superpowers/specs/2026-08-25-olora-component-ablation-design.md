# O-LoRA Component Ablation Design

## Goal

Add the two requested intermediate variants without deleting or changing
historical methods:

| Method | O-LoRA | A_Project + initialization retraction + WRP | Effective-update drift loss |
| --- | :---: | :---: | :---: |
| `olora_hard_only` | yes | yes | no |
| `olora_effective_only` | yes | no | yes |

The hard package is intentionally bundled. Its purpose is to isolate the
legacy hard protection path from the effective-update regularizer, not to
create a larger factorial ablation.

## Method Wiring

`olora_hard_only` is the legacy hard package with
`apply_wrp=True`, `project_a_gradients=True`, `retract_initialization=True`,
and `lambda_eff=0`. `olora_effective_only` retains only the effective-update
drift loss, with WRP, A projection, and initialization retraction disabled.
`bod_olora` remains unchanged and outside this cohort.

## Experiment Recipes

Two isolated recipes use the same official v3 Order-1/Qwen3-8B/three-seed
protocol and the two methods above:

- `olora_component_trace_v1`: two tasks (`DBpedia -> Amazon`), mechanism probes
  with the existing 512-sample, step-10, final-step contract.
- `olora_component_ablation_v1`: all four official tasks, standard CL metrics,
  and the same probe settings so Task-2 mechanism rows can be joined without
  changing training/evaluation hyperparameters.

Both recipes use fresh output roots and namespace `revision`; neither is part
of `main`, the legacy `olora_ablation_v1/v2` recipes, or any old result merge.

## Acceptance Criteria

- Registry/config validation accepts `olora_hard_only`.
- Tests prove hard-only has WRP, A-gradient projection, initialization
  retraction, zero effective loss, and O-LoRA weight `0.5` by default.
- Existing `bod_olora`, `olora_effective_only`, and legacy recipes are unchanged.
- New recipes expand to 6 cells each (2 methods x 3 seeds), with expected
  model, benchmark, order, variant, probe, and max-task overrides.
- Full focused tests and compile checks pass before any remote deployment.
