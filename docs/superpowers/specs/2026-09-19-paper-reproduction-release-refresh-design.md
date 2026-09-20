# Paper Reproduction Repository Refresh Design

## Goal

Refresh the existing anonymous reproduction repository in place so that its
public surface reproduces the experiments used by the current paper and the
two approved additions, without publishing results or rebuilding the project
from scratch.

The release target is the linked worktree on branch
`feat/faithful-baselines-bsr`. The existing library, method implementations,
configuration system, audit framework, and test suite remain the foundation.

## Release Boundary

The public repository contains source code only:

- Python package code under `src/sfor_cl/`;
- frozen experiment and method configurations under `configs/`;
- portable preparation, execution, evaluation, audit, and reporting scripts;
- unit, integration, smoke, and golden tests that do not require paper result
  artifacts;
- bilingual reproduction documentation;
- manifests and download/verification code for user-supplied model and dataset
  assets.

The public repository excludes:

- `artifacts/`, `runs/`, reports generated from completed runs, predictions,
  checkpoints, logs, and remote archives;
- model weights and downloaded benchmark data;
- SSH credentials, hostnames, usernames, tokens, local absolute paths, and
  AutoDL-specific queue or watchdog scripts;
- failed or diagnostic result cohorts, including the legacy quantized Mistral
  run;
- result values copied into documentation as if they were bundled outputs.

Local excluded files remain untouched. Exclusion is enforced through ignore
rules, release packaging checks, and documentation rather than deleting the
researcher's local evidence.

## Paper-Scoped Experiment Surface

The README and release checks expose one command path for each current paper
experiment:

1. Qwen3-8B Standard CL main comparison over the reported methods, three task
   orders, and seeds `38`, `42`, and `2026`.
2. Projected-LoRA/SFOR component ablation.
3. O-LoRA hard-protection main completion and the nested Order-1 ablation:
   initialization retraction, retraction plus `A`-gradient projection, and
   full hard protection with WRP.
4. Projected-LoRA/SFOR and O-LoRA-family mechanism traces used for BOD,
   effective-update, KL, and WRP diagnostics.
5. Zero-shot MMLU evaluation, including O-LoRA hard protection on the three
   final Order-1 checkpoints.
6. The approved second-backbone comparison: unquantized BF16
   `mistralai/Mistral-7B-v0.3`, `official_cl_benchmark_v3`, Order-1, methods
   `seq_lora`, `olora`, `olora_hard_only`, `projected_lora`, and `sfor`, and
   seeds `38`, `42`, and `2026`.

Rank sweeps, model scaling, the 15-task benchmark, InfLoRA experiments, and
legacy BSR variants are not exposed as current-paper reproduction commands.
Existing historical implementation files may remain when shared code depends
on them, but they are not listed in the paper experiment manifest, quick start,
or default reproduction recipe.

## Incremental Architecture

No new repository or parallel implementation is created. The refresh adds a
small paper-release layer to the current system:

- a machine-readable paper experiment manifest defines the authoritative
  recipe names and expected grids;
- existing recipe expansion code remains the single source of executable
  commands;
- release tests compare each manifest entry with its expanded cells so that
  method, model, benchmark, order, and seed drift fails locally;
- README commands call the same scripts covered by those tests;
- packaging and privacy checks reject generated artifacts and machine-specific
  launch helpers.

The legacy `second_backbone_order1_v1` recipe is retained only if required to
read old local metadata. It is marked legacy and is excluded from the release
manifest. The active second-backbone recipe is
`second_backbone_order1_v2`, using the official benchmark contract and
`quantization: none`.

## Reproduction Data Flow

1. The user installs the package and optional development dependencies.
2. Model download helpers place weights in ignored local storage and record a
   local lock file.
3. Official Standard CL import and verification scripts create the ignored
   benchmark asset and verify its source commit, labels, row counts, and
   checksums.
4. A dry-run expands a named paper recipe and displays the exact cells without
   loading a model.
5. An executed cell writes its manifest, resolved configuration, checkpoints,
   predictions, metrics, and logs under ignored output roots.
6. Evaluation and audit scripts consume those local outputs and produce local
   tables or summaries; no precomputed result is required from Git.

Every counted experiment records the resolved model, benchmark contract,
method, order, seed, deployment identity, and asset identity. A missing or
inconsistent asset fails before paid training begins.

## Documentation Design

`README.md` and `README_zh-CN.md` describe the same release contract and are
organized around reproducible outcomes:

- environment installation;
- model and official dataset preparation;
- lightweight verification and dry-run;
- one command block per paper experiment family;
- expected local output structure;
- how to resume and audit an interrupted run;
- hardware expectations without publishing measured result values;
- explicit exclusions and privacy rules.

Host-specific paths such as `/diskd/znsoft`, `/root/autodl-tmp`, and Windows
drive paths are replaced in public examples by user-provided output arguments
or documented environment variables. No example embeds a real credential.

## Error Handling And Safety

- Recipe execution refuses unknown model, benchmark, method, order, or seed
  combinations.
- Official benchmark execution refuses missing or mismatched asset hashes.
- Model loading refuses absent local snapshots and reports the documented
  preparation command.
- Deferred evaluation verifies checkpoint and protocol identity before use.
- Resume behavior never treats a partial cell as complete.
- Release packaging fails if generated result directories, secrets, absolute
  local paths, or remote-only launch scripts would enter the archive.
- Existing untracked local artifacts are ignored, not deleted.

## Verification

The refresh is complete only when all of the following pass:

1. Exact-grid tests for the main comparison, hard-protection cohorts, MMLU
   extension, mechanism traces, and 15-cell second-backbone recipe.
2. Dry-run tests for every command documented in both READMEs.
3. Official asset validation and checkpoint/resume tests using synthetic or
   tiny fixtures.
4. The full non-GPU test suite.
5. Editable-install and CLI smoke tests in a clean environment.
6. `git diff --check`, tracked-large-file inspection, secret scanning, and
   absolute-path scanning.
7. A source-package audit confirming that no result, checkpoint, prediction,
   model weight, downloaded dataset, or local deployment record is included.

The repository is then committed on `feat/faithful-baselines-bsr`. Publishing
or merging is a separate final action after the user reviews the diff.

