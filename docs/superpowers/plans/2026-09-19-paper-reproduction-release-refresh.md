# Paper Reproduction Repository Refresh Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Incrementally refresh the existing `feat/faithful-baselines-bsr` worktree into a source-only repository that reproduces every experiment in the current paper plus the approved hard-protection MMLU and unquantized Mistral second-backbone additions.

**Architecture:** Keep the existing configuration-driven training stack and add a thin, machine-readable paper-release manifest that selects exact slices from existing recipes. Finalize the two new experiment paths, make documentation consume the same public contract, and harden source packaging so generated results and machine-specific helpers cannot enter the release.

**Tech Stack:** Python 3.10+, PyTorch, Transformers, PEFT, Hydra/OmegaConf, PyYAML, pytest, Hatchling, Git.

## Global Constraints

- Work in the existing linked worktree `D:\Desktop\Research\my_first\my_first_formal-faithful-baselines-bsr` on branch `feat/faithful-baselines-bsr`; do not create another repository or worktree.
- Preserve all pre-existing and current uncommitted work. Never reset, delete, or overwrite local experiment evidence.
- Publish source code only. Do not track results, predictions, checkpoints, logs, model weights, downloaded datasets, deployment records, or remote archives.
- Do not modify the paper BibTeX database.
- The public experiment surface is limited to current-paper experiments, O-LoRA hard-protection MMLU, and the approved second-backbone experiment.
- The active second-backbone contract is unquantized BF16 `mistralai/Mistral-7B-v0.3` on `official_cl_benchmark_v3`; the legacy 4-bit Mistral cohort is not paper evidence.
- Seeds are exactly `38`, `42`, and `2026`; LoRA rank and alpha are `8` and `32` unless an existing paper experiment explicitly fixes another value.
- All edits use `apply_patch`; generated formatting may use the repository's normal formatter.
- Each task commits only its own reviewed files.

---

### Task 1: Reconcile the pending experiment implementation

**Files:**
- Modify: `src/sfor_cl/runtime/revision_experiments.py`
- Modify: `scripts/run_revision_slice.py`
- Modify: `src/sfor_cl/config/presets.py`
- Modify: `model/manifest.yaml`
- Modify: `model/README.md`
- Modify: `data/manifest.yaml`
- Create/retain: `configs/experiment/revision/qwen3_mmlu_hard_training_v1.yaml`
- Create/retain: `configs/experiment/revision/second_backbone_order1_v2.yaml`
- Create/retain: `configs/model/mistral_7b_base.yaml`
- Test: `tests/unit/test_ablation_experiments.py`
- Test: `tests/unit/test_config.py`
- Test: `tests/unit/test_revision_protocol.py`

**Interfaces:**
- Consumes: `expand_revision_recipe(name: str) -> tuple[ExperimentCell, ...]`, the existing model preset loader, and `official_cl_benchmark_v3`.
- Produces: exact `qwen3_mmlu_hard_training_v1` and `second_backbone_order1_v2` recipe grids and a public Mistral Base model alias.

- [ ] **Step 1: Capture and classify the existing dirty diff**

Run:

```powershell
git status --short
git diff -- README.md README_zh-CN.md data/manifest.yaml model/README.md model/manifest.yaml scripts/run_revision_slice.py src/sfor_cl/config/presets.py src/sfor_cl/runtime/revision_experiments.py tests/unit/test_ablation_experiments.py tests/unit/test_config.py tests/unit/test_revision_protocol.py
```

Expected: only recent MMLU/second-backbone and supporting compatibility changes appear. Record unrelated files and leave them untouched for their owning task.

- [ ] **Step 2: Write failing exact-grid tests for the active second backbone**

Add a test equivalent to:

```python
def test_second_backbone_v2_is_exact_unquantized_official_grid() -> None:
    cells = expand_revision_recipe("second_backbone_order1_v2")
    assert len(cells) == 15
    assert {cell.model for cell in cells} == {"mistral_7b_base"}
    assert {cell.benchmark for cell in cells} == {"official_cl_benchmark_v3"}
    assert {cell.method for cell in cells} == {
        "seq_lora", "olora", "olora_hard_only", "projected_lora", "sfor"
    }
    assert {cell.order for cell in cells} == {"order_1"}
    assert {cell.seed for cell in cells} == {38, 42, 2026}
    assert all("model.quantization=none" in cell.overrides for cell in cells)
    assert all("trainer.precision=bf16" in cell.overrides for cell in cells)
    assert all("experiment.stage_evaluation=true" in cell.overrides for cell in cells)
```

Also assert that `second_backbone_order1_v1` is explicitly marked legacy and is not substituted for v2.

- [ ] **Step 3: Run the new tests and confirm the current mismatch**

Run:

```powershell
python -m pytest tests/unit/test_ablation_experiments.py tests/unit/test_config.py tests/unit/test_revision_protocol.py -q
```

Expected: at least one new v2 contract assertion fails before reconciliation, or all pass only if the pending implementation already exactly matches the approved contract.

- [ ] **Step 4: Make the minimal recipe and preset corrections**

Ensure the v2 recipe contains explicit overrides equivalent to:

```python
overrides=(
    "model.quantization=none",
    "experiment.stage_evaluation=true",
    "method.alpha=32",
    "method.dropout=0.1",
    "trainer.precision=bf16",
    "trainer.epochs=1",
    "trainer.micro_batch_size=1",
    "trainer.gradient_accumulation_steps=8",
    "trainer.learning_rate=0.0001",
    "trainer.weight_decay=0.0",
    "trainer.scheduler=constant",
    "trainer.max_input_length=512",
    "evaluation.max_new_tokens=50",
    "evaluation.decoding=free_greedy",
    "probe.enabled=false",
)
```

Use a portable output default controlled by the caller rather than hard-coding `/diskd/znsoft` or `/root/autodl-tmp` in the public v2 recipe. Keep v1 isolated as legacy metadata compatibility only.

- [ ] **Step 5: Verify recipe dry-runs**

Run:

```powershell
$env:PYTHONPATH='src'
python scripts/run_revision_slice.py --recipe qwen3_mmlu_hard_training_v1
python scripts/run_revision_slice.py --recipe second_backbone_order1_v2
```

Expected: the first command prints exactly 3 Qwen3-8B `olora_hard_only` Order-1 cells; the second prints exactly 15 unquantized Mistral official-protocol cells. Neither command loads a model.

- [ ] **Step 6: Run focused tests and commit**

Run:

```powershell
python -m pytest tests/unit/test_ablation_experiments.py tests/unit/test_config.py tests/unit/test_revision_protocol.py -q
git diff --check
```

Expected: all focused tests pass and `git diff --check` reports no errors.

Commit only the Task 1 files:

```powershell
git add src/sfor_cl/runtime/revision_experiments.py scripts/run_revision_slice.py src/sfor_cl/config/presets.py model/manifest.yaml model/README.md data/manifest.yaml configs/experiment/revision/qwen3_mmlu_hard_training_v1.yaml configs/experiment/revision/second_backbone_order1_v2.yaml configs/model/mistral_7b_base.yaml tests/unit/test_ablation_experiments.py tests/unit/test_config.py tests/unit/test_revision_protocol.py
git commit -m "feat: add current paper extension recipes"
```

---

### Task 2: Finalize reproducible O-LoRA hard-protection MMLU evaluation

**Files:**
- Modify: `src/sfor_cl/runtime/mmlu_bsr_experiments.py`
- Modify: `src/sfor_cl/evaluation/mmlu.py`
- Create/retain: `scripts/run_mmlu_hard_protection_v1.py`
- Test: `tests/unit/test_mmlu_bsr_experiments.py`
- Test: `tests/unit/test_mmlu_evaluation.py`
- Create/retain: `tests/unit/test_mmlu_hard_runner.py`

**Interfaces:**
- Consumes: completed Order-1 `olora_hard_only` stage-04 adapters for seeds `38`, `42`, and `2026`, plus the existing zero-shot MMLU evaluator.
- Produces: a resumable three-cell evaluation command that generates local manifests, per-seed metrics, predictions, and `ddof=1` summary statistics without bundling them in Git.

- [ ] **Step 1: Write checkpoint-discovery and resume tests**

Cover these exact behaviors:

```python
def test_hard_mmlu_discovers_exact_three_final_adapters(tmp_path: Path) -> None:
    checkpoints = build_three_complete_hard_protection_runs(tmp_path)
    cells = discover_hard_protection_mmlu_checkpoints(tmp_path)
    assert [(cell.order, cell.seed) for cell in cells] == [
        ("order_1", 42), ("order_1", 2026), ("order_1", 38)
    ]
    assert {cell.adapter_path for cell in cells} == checkpoints


def test_hard_mmlu_rejects_wrong_method_or_incomplete_stage(tmp_path: Path) -> None:
    build_invalid_checkpoint_cohort(tmp_path)
    with pytest.raises(ValueError):
        discover_hard_protection_mmlu_checkpoints(tmp_path)
```

Add runner tests proving a completed cell is resumed without re-evaluation and `std` uses `statistics.stdev`/sample standard deviation.

- [ ] **Step 2: Run focused tests and observe failures**

Run:

```powershell
python -m pytest tests/unit/test_mmlu_bsr_experiments.py tests/unit/test_mmlu_evaluation.py tests/unit/test_mmlu_hard_runner.py -q
```

Expected: new negative-path or resume assertions fail until the implementation is complete.

- [ ] **Step 3: Complete the minimal evaluator implementation**

The CLI must accept portable arguments rather than fixed machine paths:

```text
--runs-root PATH
--model-root PATH
--mmlu-root PATH
--output-root PATH
--batch-size INTEGER
--dry-run
```

`--dry-run` must validate arguments and display the three cells without loading the model or dataset. A real run must verify model, method, order, seed, final stage, adapter files, and checkpoint identity before evaluation.

- [ ] **Step 4: Verify help, dry-run, and tests**

Run:

```powershell
$env:PYTHONPATH='src'
python scripts/run_mmlu_hard_protection_v1.py --help
python -m pytest tests/unit/test_mmlu_bsr_experiments.py tests/unit/test_mmlu_evaluation.py tests/unit/test_mmlu_hard_runner.py -q
git diff --check
```

Expected: help exits 0; all tests pass; no generated result is written under the repository during tests.

- [ ] **Step 5: Commit**

```powershell
git add src/sfor_cl/runtime/mmlu_bsr_experiments.py src/sfor_cl/evaluation/mmlu.py scripts/run_mmlu_hard_protection_v1.py tests/unit/test_mmlu_bsr_experiments.py tests/unit/test_mmlu_evaluation.py tests/unit/test_mmlu_hard_runner.py
git commit -m "feat: reproduce hard-protection MMLU evaluation"
```

---

### Task 3: Add the authoritative paper-release manifest and verifier

**Files:**
- Create: `configs/reproduction/paper_release.yaml`
- Create: `src/sfor_cl/runtime/reproduction_release.py`
- Create: `scripts/verify_paper_release.py`
- Create: `tests/unit/test_reproduction_release.py`

**Interfaces:**
- Consumes: `expand_revision_recipe()` and script entry points already present in the repository.
- Produces: `load_release_manifest(path: Path) -> ReleaseManifest` and `verify_release_manifest(manifest: ReleaseManifest) -> ReleaseAudit`.

- [ ] **Step 1: Write failing manifest tests**

The canonical manifest must declare only these paper-facing families:

```yaml
schema_version: 1
recipe_slices:
  - recipe: main
    models: [qwen3_8b_base]
    benchmark: official_cl_benchmark_v3
    methods:
      - seq_lora
      - inc_lora
      - replay_5pct
      - lwf
      - ewc
      - projected_lora
      - olora
      - n_lora
      - sd_lora
      - sfor
    orders: [order_1, order_2, order_3]
    seeds: [42, 2026, 38]
  - recipe: projected_ablation_v1
  - recipe: olora_hard_protection_v1
  - recipe: sfor_family_trace_v1
  - recipe: olora_component_trace_v1
  - recipe: olora_component_family_trace_completion_v1
  - recipe: olora_component_ablation_v1
  - recipe: qwen3_mmlu_hard_training_v1
  - recipe: second_backbone_order1_v2
standalone_entrypoints:
  - scripts/run_mmlu_general_ability_v1.py
  - scripts/run_mmlu_hard_protection_v1.py
excluded_recipes:
  - second_backbone_order1_v1
  - rank_ablation_v1
  - qwen3_scaling_v1
```

Tests must reject duplicate entries, missing scripts, unknown recipes, a legacy v1 second backbone in the public list, unexpected seeds, and v2 cells with quantization enabled.

- [ ] **Step 2: Run the new test and confirm failure**

Run:

```powershell
python -m pytest tests/unit/test_reproduction_release.py -q
```

Expected: import or missing-manifest failure.

- [ ] **Step 3: Implement the typed loader and verifier**

Use frozen dataclasses and explicit validation. The verifier must expand every recipe, apply declared filters, assert non-empty unique cells, and return serializable audit data containing recipe, cell count, models, benchmarks, methods, orders, and seeds. It must not import Torch or load datasets/models.

- [ ] **Step 4: Add a CLI that prints the audit**

The CLI contract is:

```powershell
$env:PYTHONPATH='src'
python scripts/verify_paper_release.py --manifest configs/reproduction/paper_release.yaml
```

Expected: exit 0 and JSON output listing every public recipe slice and standalone entry point. Invalid contracts exit nonzero with a precise message.

- [ ] **Step 5: Run tests and commit**

```powershell
python -m pytest tests/unit/test_reproduction_release.py tests/unit/test_ablation_experiments.py -q
python scripts/verify_paper_release.py --manifest configs/reproduction/paper_release.yaml
git diff --check
git add configs/reproduction/paper_release.yaml src/sfor_cl/runtime/reproduction_release.py scripts/verify_paper_release.py tests/unit/test_reproduction_release.py
git commit -m "feat: define paper reproduction release surface"
```

---

### Task 4: Enforce a source-only release boundary

**Files:**
- Modify: `.gitignore`
- Modify: `scripts/package_committed_source.py`
- Modify: `tests/unit/test_committed_deployment.py`
- Create: `tests/smoke/test_release_hygiene.py`
- Untrack while preserving locally: generated JSON assets under `data/official_cl_benchmark_v1/`

**Interfaces:**
- Consumes: a committed Git tree.
- Produces: a deterministic source archive and an audit failure when forbidden content is tracked.

- [ ] **Step 1: Write failing hygiene tests**

Assert that packaging rejects paths under these roots or patterns:

```python
FORBIDDEN_RELEASE_PARTS = {
    "artifacts", "runs", "reports", "predictions", "checkpoints", "logs"
}
FORBIDDEN_SUFFIXES = {".pt", ".bin", ".safetensors", ".ckpt", ".tar", ".gz"}
```

Add fixtures containing a fake SSH private key header, an `hf_` token, a Windows absolute path, `/root/autodl-tmp`, and `/diskd/znsoft`; verify the scanner reports the exact offending tracked file. Allow documentation to mention forbidden path patterns only inside the design/plan files or scanner test fixtures through an explicit allowlist.

Also assert that generated benchmark JSON under
`data/official_cl_benchmark_v1/<task>/` is rejected while source helpers such
as `data/download.py`, `data/verify.py`, `model/download.py`, manifests, and
READMEs remain in the package.

- [ ] **Step 2: Run failing tests**

```powershell
python -m pytest tests/unit/test_committed_deployment.py tests/smoke/test_release_hygiene.py -q
```

Expected: failures because generated `artifacts/` and remote-only helpers are not yet covered by release rules.

- [ ] **Step 3: Add precise ignore and package rules**

Append exact local exclusions without deleting local files:

```gitignore
artifacts/
docs/audits/
scripts/*autodl*.sh
data/official_cl_benchmark_v1/**/*.json
data/official_cl_benchmark_v1/manifest.json
```

Remove already tracked generated benchmark JSON from the Git index while
preserving the working-tree copies:

```powershell
git rm --cached -- data/official_cl_benchmark_v1/agnews/*.json data/official_cl_benchmark_v1/amazon/*.json data/official_cl_benchmark_v1/dbpedia/*.json data/official_cl_benchmark_v1/yahoo/*.json data/official_cl_benchmark_v1/manifest.json
```

Change the packager so it fails rather than silently including any forbidden tracked file. Replace the current whole-root exclusion for `data/` and `model/` with path-specific runtime exclusions, so download/verification source, YAML manifests, and READMEs are included while generated assets and weights are excluded.

- [ ] **Step 4: Verify the current tracked tree and package fixture**

Run:

```powershell
python -m pytest tests/unit/test_committed_deployment.py tests/smoke/test_release_hygiene.py -q
git ls-files | Select-String -Pattern '(^|/)(artifacts|runs|predictions|checkpoints|logs)/|data/official_cl_benchmark_v1/.+\.json$|\.(pt|bin|safetensors|ckpt|tar|gz)$'
git diff --check
```

Expected: tests pass and the tracked-file search returns no release artifact.

- [ ] **Step 5: Commit**

```powershell
git add .gitignore data/official_cl_benchmark_v1 scripts/package_committed_source.py tests/unit/test_committed_deployment.py tests/smoke/test_release_hygiene.py
git commit -m "chore: enforce source-only release boundary"
```

---

### Task 5: Align bilingual reproduction documentation with executable recipes

**Files:**
- Modify: `README.md`
- Modify: `README_zh-CN.md`
- Modify: `data/README.md`
- Modify: `model/README.md`
- Modify: `tests/smoke/test_documentation.py`

**Interfaces:**
- Consumes: `configs/reproduction/paper_release.yaml` and the verified CLI/script entry points.
- Produces: aligned English and Chinese instructions with commands that dry-run successfully.

- [ ] **Step 1: Write failing documentation assertions**

Tests must require both READMEs to contain:

```text
verify_paper_release.py
official_cl_benchmark_v3
run_mmlu_hard_protection_v1.py
second_backbone_order1_v2
quantization: none
38, 42, 2026
```

They must reject `second_backbone_order1_v1` as the active command, claims that Mistral uses 4-bit, bundled-result instructions, and host-specific output roots.

- [ ] **Step 2: Run the documentation test and observe failure**

```powershell
python -m pytest tests/smoke/test_documentation.py -q
```

Expected: failure because the current README still presents the legacy 4-bit v1 second-backbone command and result-bundle workflow.

- [ ] **Step 3: Rewrite only the affected documentation sections**

Keep the existing repository introduction and method description. Update Paper Scope, Data Preparation, Quick Start, Full Experiment Grid, MMLU, Second Backbone, Expected Outputs, and Release/Privacy sections. Remove result-bundle shipping language and replace it with local output/audit instructions.

Every public command must either use relative defaults or explicit placeholders such as:

```bash
export SFOR_OUTPUT_ROOT=/path/to/local/runs
PYTHONPATH=src python scripts/run_revision_slice.py \
  --recipe second_backbone_order1_v2 \
  --model mistral_7b_base
```

The Mistral preparation instructions must download the Base model without quantization, and both languages must state that only model identity/architecture/tokenizer differ from the Qwen3 protocol.

- [ ] **Step 4: Verify commands and bilingual alignment**

Run:

```powershell
python -m pytest tests/smoke/test_documentation.py -q
$env:PYTHONPATH='src'
python scripts/verify_paper_release.py --manifest configs/reproduction/paper_release.yaml
python scripts/run_revision_slice.py --recipe second_backbone_order1_v2 --model mistral_7b_base
python scripts/run_mmlu_hard_protection_v1.py --help
git diff --check
```

Expected: all checks pass; the second-backbone dry-run prints 15 cells; the MMLU command exits 0 without needing assets.

- [ ] **Step 5: Commit**

```powershell
git add README.md README_zh-CN.md data/README.md model/README.md tests/smoke/test_documentation.py
git commit -m "docs: align paper reproduction instructions"
```

---

### Task 6: Integrate pending runtime fixes and complete release verification

**Files:**
- Review/modify only if required: `src/sfor_cl/methods/base_svd.py`
- Review/modify only if required: `src/sfor_cl/training/checkpoint.py`
- Review/modify only if required: `src/sfor_cl/training/engine.py`
- Review/modify only if required: `src/sfor_cl/training/runner.py`
- Review/modify only if required: `tests/unit/test_checkpoint_compaction.py`
- Review/modify only if required: `tests/unit/test_optimizer_steps.py`
- Modify: `README.md` and `README_zh-CN.md` only for corrections found by verification

**Interfaces:**
- Consumes: all preceding committed tasks and the current pending runtime diff.
- Produces: a passing source-only release candidate on `feat/faithful-baselines-bsr`.

- [ ] **Step 1: Review each remaining dirty runtime change against an owning experiment**

Run:

```powershell
git status --short
git diff -- src/sfor_cl/methods/base_svd.py src/sfor_cl/training/checkpoint.py src/sfor_cl/training/engine.py src/sfor_cl/training/runner.py tests/unit/test_checkpoint_compaction.py tests/unit/test_optimizer_steps.py
```

For each hunk, identify the paper experiment or portability requirement it supports. Revert nothing automatically. If a hunk has no release purpose, leave it uncommitted and report it separately.

- [ ] **Step 2: Run focused runtime tests**

```powershell
python -m pytest tests/unit/test_checkpoint_compaction.py tests/unit/test_optimizer_steps.py tests/unit/test_sequence_metrics.py tests/unit/test_olora_fidelity.py -q
```

Expected: all pass. Any failure is debugged before committing the associated runtime hunk.

- [ ] **Step 3: Commit only justified runtime changes**

```powershell
git add src/sfor_cl/methods/base_svd.py src/sfor_cl/training/checkpoint.py src/sfor_cl/training/engine.py src/sfor_cl/training/runner.py tests/unit/test_checkpoint_compaction.py tests/unit/test_optimizer_steps.py
git diff --cached --check
git commit -m "fix: harden reproducible experiment execution"
```

Skip the commit if no remaining runtime change is required.

- [ ] **Step 4: Run the complete non-GPU verification suite**

Run:

```powershell
python -m pytest -m "not gpu" -q
python -m ruff check src tests scripts
python -m mypy src/sfor_cl
python -m build
```

Expected: zero test, lint, type-check, or build failures. If an optional local dependency is absent, install from `.[dev]` in the repository environment and rerun rather than weakening checks.

- [ ] **Step 5: Verify a clean installation and CLI smoke test**

Create a temporary virtual environment outside the repository, install the built wheel, and run:

```powershell
sfor-cl --help
python scripts/verify_paper_release.py --manifest configs/reproduction/paper_release.yaml
```

Expected: both commands exit 0 without repository-only imports.

- [ ] **Step 6: Build and inspect the source-only archive**

Run from a committed tree:

```powershell
python scripts/package_committed_source.py --repo . --commit HEAD --archive ..\sfor-source-release.tar --metadata ..\sfor-source-release.json
tar -tf ..\sfor-source-release.tar
```

Expected: the archive contains source, configs, scripts, tests, and documentation; it contains no artifacts, results, predictions, checkpoints, weights, downloaded datasets, logs, remote archives, credentials, or machine-specific queue scripts.

- [ ] **Step 7: Final Git and privacy audit**

```powershell
git status --short --branch
git diff --check HEAD
git log --oneline --decorate -8
git ls-files | Select-String -Pattern 'artifacts|predictions|checkpoints|autodl|\.pt$|\.bin$|\.safetensors$'
```

Expected: only explicitly reported local ignored/unowned changes remain; all release commits are on `feat/faithful-baselines-bsr`; tracked-file scans find no prohibited release content.

- [ ] **Step 8: Present the release diff for user approval**

Report the exact commits, tests, remaining local-only files, and archive audit. Do not push, merge, open a pull request, or delete local artifacts until the user explicitly approves publication.
