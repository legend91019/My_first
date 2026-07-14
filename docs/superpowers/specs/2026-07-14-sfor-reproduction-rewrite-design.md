# SFOR Paper Reproduction Repository Design

## 1. Purpose

Build a clean-room research repository that reproduces every experiment in
"On the Instability of Orthogonal LoRA in Continual Learning" from explicit,
composable configurations.

The repository is not a cleanup of the historical scripts. The paper,
published experiment definitions, and verified mathematical behavior are the
specification. Historical code may be consulted for intent but is never copied
into the runtime implementation.

## 2. Success Criteria

The repository is complete when all of the following hold:

1. Every paper table and figure maps to a named experiment or report config.
2. Models and datasets can be prepared from documented download commands.
3. No model weight, dataset, checkpoint, or generated result is tracked by Git.
4. Training, evaluation, aggregation, and plotting are separate stages with
   typed input and output contracts.
5. SeqFT, EWC, Base SVD, O-LoRA, SFOR, Mature SFOR, and SD-LoRA share one
   training engine and differ only through method strategies and config.
6. A run records its resolved config, source revision, model lock, dataset
   fingerprints, package versions, seed, hardware, and output checksums.
7. All data-driven paper tables and figures are regenerated from new run
   outputs. Historical CSV, PDF, and image files are not inputs.
8. Mathematical unit tests verify the SFOR, WRP, adaptive projection, and SOBE
   invariants independently of a large language model.
9. Smoke tests run without downloading a billion-parameter model.
10. Full reproduction recipes use seeds 42, 2026, and 38.

## 3. Reproduction Standard

The target is protocol-complete and numerically comparable reproduction, not
bitwise identity across CUDA versions and GPU models.

Three levels are reported separately:

- Coverage complete: every paper artifact has all required run cells.
- Functionally reproduced: every recipe completes and produces valid outputs.
- Numerically reproduced: aggregate values meet declared per-artifact
  tolerances and preserve the paper's qualitative conclusions.

A report must never silently omit a missing method, model, task, epoch, rank,
or seed. Report generation fails with a list of missing run cells.

## 4. Repository Layout

```text
my_first_formal/
|-- README.md
|-- LICENSE
|-- CITATION.cff
|-- pyproject.toml
|-- uv.lock
|-- .gitignore
|-- model/
|   |-- README.md
|   |-- manifest.yaml
|   |-- download.py
|   |-- verify.py
|   `-- weights/                  # ignored
|-- data/
|   |-- README.md
|   |-- manifest.yaml
|   |-- download.py
|   |-- verify.py
|   `-- prepared/                 # ignored
|-- configs/
|   |-- config.yaml
|   |-- model/
|   |-- benchmark/
|   |-- method/
|   |-- trainer/
|   |-- evaluation/
|   |-- probe/
|   |-- report/
|   `-- experiment/paper/
|-- src/sfor_cl/
|   |-- cli.py
|   |-- config/
|   |-- data/
|   |-- models/
|   |-- methods/
|   |-- subspaces/
|   |-- training/
|   |-- evaluation/
|   |-- probes/
|   |-- reporting/
|   `-- runtime/
|-- scripts/
|   |-- prepare.py
|   |-- train.py
|   |-- evaluate.py
|   |-- report.py
|   `-- reproduce.py
|-- tests/
|   |-- unit/
|   |-- integration/
|   |-- smoke/
|   `-- fixtures/
|-- docs/
|   |-- paper_map.md
|   |-- reproduction.md
|   |-- methods.md
|   |-- metrics.md
|   `-- historical_audit.md
|-- runs/                          # ignored
`-- reports/                       # ignored
```

The root `model/` directory owns downloaded assets. Python model integration
lives under `src/sfor_cl/models/`, avoiding import ambiguity.

## 5. Configuration Composition

Hydra and structured dataclass schemas provide configuration composition.
Hydra working-directory changes are disabled.

Configuration axes are independent:

- model: repository alias, local path, architecture adapter, quantization
- benchmark: tasks, order, split, formatter, task metric
- method: trainable parameters, regularizers, projections, expansion
- trainer: optimizer, scheduler, epochs, batch, accumulation, precision
- evaluation: generation and metric settings
- probe: norms, orthogonality, drift, memory
- experiment: a paper-specific composition and sweep definition

Unknown keys and incompatible combinations fail before a model is loaded.
Examples include Mature SFOR without a rank cap, 4-bit training on unsupported
hardware, or an evaluation metric not registered for a task.

Representative command:

```text
python -m sfor_cl.cli run experiment=paper/trace_main_7b_1epoch \
  method=mature_sfor seed=42
```

The fully resolved config is saved before training begins.

## 6. Model Acquisition

Model weights are never committed or downloaded implicitly by training.

The model manifest contains these aliases:

| Alias | Repository |
| --- | --- |
| llama2_7b_hf | meta-llama/Llama-2-7b-hf |
| qwen2_5_3b_instruct | Qwen/Qwen2.5-3B-Instruct |
| qwen2_5_1_5b | Qwen/Qwen2.5-1.5B |
| qwen2_5_32b | Qwen/Qwen2.5-32B |

The downloader resolves the requested repository revision once, downloads a
local snapshot under `model/weights/<alias>/`, and writes the resolved commit
and file checksums to `model/lock.json`. Later runs use the lock, not mutable
`main`. The exact historical revisions are unknown and are not claimed.

LLaMA-2 download requires the reproducer to accept Meta's license and provide
credentials through `HF_TOKEN`. Tokens are never written to config or logs.

The verifier checks architecture, hidden size, layer count, tokenizer files,
resolved revision, and checksums. A missing model error includes the exact
download command.

## 7. Dataset Acquisition and Preparation

The dataset manifest contains repository, subset, expected splits, task type,
formatter, primary metric, and preparation version.

The 5-task classification suite is:

- ag_news
- amazon_polarity
- yelp_polarity
- dbpedia_14
- yahoo_answers_topics

The 15-task suite adds:

- glue/mnli
- glue/qqp
- glue/rte
- glue/sst2
- super_glue/wic
- super_glue/cb
- super_glue/copa
- super_glue/multirc
- super_glue/boolq
- imdb

The TRACE suite is:

- gsm8k/main
- derek-thomas/ScienceQA
- knkarthick/dialogsum
- sahil2801/CodeAlpaca-20k
- ag_news

Preparation resolves and records dataset revisions when available and always
records Hugging Face fingerprints, row counts, selected indices, split logic,
and formatter version. Split and sample selection are deterministic.

Paper recipes use the historical sample budgets:

- classification: 2,000 train and 500 test examples per task
- TRACE: 2,000 train and 250 test examples per task
- CodeAlpaca: deterministic train/test split before selection

Experiment seed controls model, dataloader, and stochastic optimization. A
separate declared split seed of 42 preserves a common dataset partition across
the three training seeds.

## 8. Model and LoRA Integration

The model factory owns tokenizer loading, padding policy, quantization,
gradient checkpointing, PEFT attachment, and architecture introspection.

Architecture adapters expose stable interfaces for:

- transformer layer enumeration
- q_proj and v_proj discovery
- LoRA A and B access
- hidden-state extraction
- safe adapter rank replacement and serialization

Paper LoRA defaults are rank 8, alpha 16, dropout 0.05, q_proj and v_proj
targets, and no bias. The repository records actual PEFT initialization: A is
initialized according to the pinned PEFT implementation and B is zero, unless
a method explicitly replaces them.

## 9. Shared Continual-Learning Engine

One engine implements the task lifecycle:

1. Load or initialize the base model and adapter.
2. Prepare the current task dataloader.
3. Ask the method strategy to prepare task state.
4. Train through the shared optimizer loop.
5. Let the strategy transform gradients or post-update parameters.
6. Save a cumulative stage checkpoint and method state.
7. Evaluate the stage on every task learned so far.
8. Save probes and a stage manifest.

Method strategies may implement these hooks:

- `on_sequence_start`
- `before_task`
- `augment_loss`
- `project_gradients`
- `before_optimizer_step`
- `after_optimizer_step`
- `after_task`
- `state_dict` and `load_state_dict`

The engine, not a method, owns gradient accumulation, optimizer stepping,
scheduler stepping, checkpoint naming, logging, and failure recovery.

AdamW paper defaults are beta1 0.9, beta2 0.999, epsilon 1e-8, peak learning
rate 1e-4, and weight decay 0. Effective batch size is 8. Scheduler length is
computed from optimizer steps after gradient accumulation, never raw batches.

## 10. Baseline Semantics

- SeqFT: sequential LoRA fine-tuning without protection.
- EWC: Fisher-weighted penalty on the same trainable LoRA parameters, with
  Fisher data source and sample count explicitly configured.
- Base SVD: historical-feature null-space projection applied to LoRA A
  gradients. It always uses previous tasks, never the current task.
- O-LoRA: allocate one new rank-`r` LoRA block for every task, freeze every
  historical block, and include all historical and current blocks in the
  forward pass. During the current task, penalize the new LoRA A block against
  the concatenated historical A blocks with the paper's soft orthogonality
  objective. The old vendored PEFT fork is not copied. Checkpoints and probes
  record both per-task block ranks and cumulative effective rank so that the
  method's unbounded rank growth is visible in every comparison.
- SD-LoRA: task-wise rank expansion and historical-gradient masking, with
  forward composition and rank growth reported explicitly.
- SFOR: freeze all LoRA B parameters after Task 1, project LoRA A updates into
  the historical null space, and apply WRP after each optimizer step.

Every baseline has a unit-level behavioral contract and a paper config.

## 11. SFOR and WRP Semantics

Task 1 trains LoRA A and B jointly at rank 8. Starting with Task 2, every B
parameter is frozen.

For each protected layer, historical features define a core subspace `V_core`
and null projector:

```text
P_null = I - V_core @ V_core.T
```

After every optimizer step, WRP operates on the actual FP32 residual:

```text
A_before = safe A immediately before optimizer.step()
A_raw = A immediately after optimizer.step()
delta = A_raw - A_before
A_safe = A_before + delta @ P_null
```

The projected FP32 result is converted back to parameter dtype. WRP is applied
once per optimizer update, not per micro-batch. The optimizer state is not
rewritten.

Required invariants are:

- B is bitwise unchanged after Task 1 for base SFOR.
- `||(A_safe - A_before) @ V_core||` is below the configured tolerance.
- WRP is a no-op when the residual already lies in the null space.
- Disabling WRP leaves gradient projection active for the ablation.

## 12. Mature SFOR Semantics

Mature SFOR combines adaptive subspace budgeting, WRP, and bounded SOBE.

For every layer:

```text
k_var = minimum rank reaching cumulative squared-singular-value energy tau
k_layer = max(k_min, min(k_var, max_k))
P_null = I - V_core[:, :k_layer] @ V_core[:, :k_layer].T
```

Paper defaults are:

| Model | tau | k_min | max_k | expansion step |
| --- | ---: | ---: | ---: | ---: |
| LLaMA-2-7B | 0.93 | 4 | 20 | 1 |
| Qwen2.5-3B | 0.95 | 4 | 32 | 2 |

Initial rank is 8 and configured maximum rank is 13. `8 -> 13` means bounded
maximum growth, not that every run finishes at rank 13.

For the paper TRACE recipe, every transition after Task 1 requests SOBE until
the cap. Actual expansion is:

```text
actual_delta_r = min(requested_delta_r, max_rank - current_rank)
```

Each expansion performs:

1. Draw candidate new B columns.
2. Remove components in the span of historical B in FP32.
3. Orthonormalize the new columns.
4. Append zero rows to A, preserving forward output exactly at expansion.
5. Mask gradients of all historical B columns.
6. Permit gradients only for newly appended B columns during the task.
7. Treat those columns as historical and frozen after the task.

Rank events record rank before, requested delta, actual delta, rank after, and
the cap. Expected five-task trajectories are bounded; for example, the 7B
step-1 recipe can end at 12 while the 3B step-2 recipe reaches the cap at 13.

Required invariants are:

- model output is unchanged immediately after expansion
- new B is orthogonal to historical B within tolerance
- historical B receives exactly zero gradient
- new B receives gradient on a non-degenerate fixture
- rank never exceeds 13
- save and reload preserve expanded shapes and masks

## 13. Evaluation Contracts

Every stage produces a task score matrix `R`, where `R[i, j]` is the official
primary score for task j after learning task i.

Classification tasks use sample-level accuracy. A generated answer is parsed
to one canonical label and compared with the gold label. Token accuracy is not
a paper metric.

TRACE uses task-specific primary scores:

- GSM8K: normalized numeric exact match
- ScienceQA: option accuracy
- DialogSum: ROUGE-L F1
- CodeAlpaca: ROUGE-L F1 under the pinned tokenizer and normalization
- AG News: class accuracy

Raw predictions and references are saved so every score can be recomputed.
Normalization and parsing failures are counted and reported.

Sequence metrics are computed from the task score matrix:

```text
AA = mean_j R[T, j]
BWT = mean_{j < T}(R[T, j] - R[j, j])
FM_j = max_{i in [j, T-1]} R[i, j] - R[T, j]
FM = mean_{j < T} FM_j
```

Representation Drift Similarity uses the initial task's fixed test examples,
the last non-padding token in the final transformer layer, and mean paired
cosine similarity between features after Task 1 and after the final task.

## 14. Probe Contracts

Step probes are optional callbacks and never alter optimization. They record:

- global LoRA A Frobenius norm
- global LoRA B Frobenius norm
- per-layer norms
- WRP pre-projection violation
- post-WRP violation
- requested and actual rank growth
- peak allocated and reserved GPU memory
- optimizer step and learning rate

Probe data is stored in Parquet with a versioned schema. Aggregate JSON is
derived from Parquet, never maintained independently.

## 15. Run Artifacts

Each run is self-contained:

```text
runs/<run_id>/
|-- manifest.json
|-- resolved_config.yaml
|-- environment.json
|-- stages/
|-- predictions/
|-- metrics/
|   |-- task_score_matrix.csv
|   `-- summary.json
|-- probes/steps.parquet
`-- checksums.json
```

Run IDs are derived from experiment name, model, method, seed, and a short
config hash. Existing complete runs are not overwritten. Resume requires an
exact config and asset-lock match.

## 16. Reporting and Plotting

Reports read only new standardized run artifacts.

The reporting layer validates the required experiment grid, aggregates the
three seeds, computes mean and standard deviation, and then renders:

- CSV tables for machine use
- LaTeX tables for the paper
- PDF figures for publication
- PNG previews for inspection

Figure 1 is rebuilt from a maintained diagram specification using Graphviz or
Matplotlib patches. Figures 2 through 9 are generated from metrics and probe
records. No historical plotted coordinates or copied image is used.

Every figure module declares required columns, units, aggregation, axis scale,
and panel layout. Plot tests verify non-empty output, finite coordinates,
expected series, labels, and no missing grid cells.

## 17. Paper Coverage Matrix

| Recipe | Paper artifacts |
| --- | --- |
| classification_scale_depth | Tables 1 and 3-6; Figure 3 |
| trace_scale_depth | Tables 2 and 7-9 |
| micro_dynamics | Figure 2 |
| component_ablation | Table 12 |
| classification_orders | Tables 10-11 |
| trace_orders | Tables 13-19 |
| orthogonal_budget | Figure 6 |
| long_horizon_15 | Figures 4-5 |
| extreme_scale_probes | Figures 7-8 |
| lora_rank_ablation | Figure 9 |
| sd_lora_comparison | Appendix E settings 1-4 across 3B and 7B |
| framework_diagram | Figure 1 |

`experiment=paper/all` expands this matrix into an auditable run plan. It can
print commands without running them, run selected cells, resume incomplete
cells, and verify completeness.

## 18. Error Handling

The CLI fails early and clearly for:

- missing or unverified model snapshots
- missing dataset fingerprints
- incompatible model architecture
- unsupported method/model combination
- invalid rank or subspace budget
- incomplete checkpoint or method state
- NaN or Inf in covariance, SVD, loss, or probes
- missing report cells
- asset lock mismatch during resume

NaN or Inf is not silently replaced in paper runs. The failed run manifest
records the stage, task, optimizer step, and diagnostic statistics.

## 19. Testing Strategy

Unit tests use small matrices and tiny torch modules to cover:

- projector symmetry and idempotence
- adaptive energy rank and clamping
- gradient projection
- per-step WRP
- B freeze behavior
- SOBE orthogonality and zero forward interference
- bounded rank growth
- EWC penalty
- task metric parsers
- AA, BWT, and FM formulas
- config validation

Integration tests use a tiny local causal LM fixture to cover two tasks, two
stage checkpoints, save/reload, evaluation, probes, and report aggregation.

Smoke tests execute every paper config in dry-run mode and validate the full
experiment grid without model downloads. GPU-marked tests are separate.

## 20. Documentation

The public README provides the shortest path from clone to one smoke run.
Detailed documents cover:

- model and dataset acquisition
- environment creation
- one experiment
- paper-wide reproduction
- result aggregation and plotting
- metric definitions
- method mathematics
- hardware and storage expectations
- known differences from the historical environment

`docs/historical_audit.md` records the discovered legacy inconsistencies,
including hard-coded paths, copied sources, task-metric errors, Base SVD data
source differences, Mature SFOR implementation snapshots, and missing asset
revisions. Historical files remain read-only and outside the formal repo.

## 21. Acceptance Gates

Implementation is accepted only after:

1. Formatting, linting, type checking, and all non-GPU tests pass.
2. Every paper config passes schema validation and dry-run expansion.
3. Model and data downloaders support download, resume, lock, and verify.
4. A tiny two-task run completes training through report generation.
5. Core geometric invariants pass in FP32 and mixed-precision simulation.
6. `paper/all --verify-only` reports no uncovered table or figure.
7. Plot and table outputs are generated solely from standardized new runs.
8. Full GPU results, when available, are reported with coverage and numerical
   status rather than an unsupported blanket reproduction claim.

## 22. Implementation Boundary

The first implementation targets the paper exactly. General-purpose plugin
systems, web dashboards, distributed schedulers, automatic hyperparameter
search, and non-paper methods are excluded. The architecture keeps explicit
interfaces so they can be added later without changing paper recipes.
