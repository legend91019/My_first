# O-LoRA Component Ablation Design

## Goal

Add the two intermediate variants needed to attribute the legacy `bod_olora`
result without deleting or changing historical methods:

| Method | O-LoRA | A_Project + initialization retraction + WRP | Effective-update drift loss |
| --- | :---: | :---: | :---: |
| `olora` | yes | no | no |
| `olora_hard_only` | yes | yes | no |
| `olora_effective_only` | yes | no | yes |
| `bod_olora` | yes | yes | yes |

The hard package is intentionally bundled. Its purpose is to isolate the
legacy hard protection path from the effective-update regularizer, not to
create a larger factorial ablation.

## Method Wiring

`olora_hard_only` is an `EffectiveUpdateBsrStrategy` around `OLoraStrategy`
with the legacy task-block settings, `apply_wrp=True`,
`project_a_gradients=True`, `retract_initialization=True`, and
`lambda_eff=0.0`. This preserves O-LoRA orthogonality and historical-block
freezing while disabling only the effective-update loss. `bod_olora` remains
unchanged. `olora_effective_only` remains the existing clean composition with
`lambda_eff` configurable, WRP/A projection/initialization retraction disabled.

## Experiment Recipes

Two isolated recipes use the same official v3 Order-1/Qwen3-8B/three-seed
protocol and four methods above:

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
- New recipes expand to 12 cells each (4 methods x 3 seeds), with expected
  model, benchmark, order, variant, probe, and max-task overrides.
- Full focused tests and compile checks pass before any remote deployment.
