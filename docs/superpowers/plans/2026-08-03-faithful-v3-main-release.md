# Faithful Standard CL v3 Main Release Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Migrate the revision main, validation-selection, and reporting paths to the frozen faithful Standard CL v3 contract, verify the exact 288-cell dry-run, and deploy the exact committed tracked tree without touching remote runtime assets.

**Architecture:** The Python recipe remains executable truth and the YAML files are checked mirrors. Selection lock schema 2 binds every selected value to the official benchmark, asset, split, protocol, and deployment identities. Reporting validates complete per-cell evidence, aggregates three seeds inside each order, and computes Avg only from the three order means. Deployment is generated from Git objects and verified by deterministic SHA-256 manifests.

**Tech Stack:** Python 3.11+, dataclasses, JSON/YAML, pytest, Ruff, Git archive, OpenSSH/SFTP-compatible remote deployment.

## Global Constraints

- Preserve every existing `data`, `model`, `runs`, `logs`, `failed_runs`, and completed v3 anchor asset locally and remotely.
- Do not execute validation training, baseline gates, or the 288-cell main grid in this scope.
- The main grid is exactly 16 methods x 2 models x 3 orders x 3 seeds = 288 cells.
- Every main and validation cell uses `official_cl_benchmark_v3`; no `standard_cl_4` selection can enter a v3 lock.
- Fixed methods are `seq_lora`, `inc_lora`, `replay_5pct`, `projected_lora`, `sd_lora`, and `mature_sfor`.
- Selected methods are `lwf`, `ewc`, `olora`, `n_lora`, `inflora`, `cl_lora`, `gorp`, `sfor`, `olora_bsr`, and `sd_lora_bsr`, each with exactly four existing candidates.
- `sfor` is the only Projected LoRA plus BSR row; no seventeenth alias is allowed.
- Main execution remains blocked until a valid schema-2 lock is produced in a later window.
- Remote deployment records exact commit, tree, archive, and tracked-file hashes without converting the remote workspace to Git.

---

### Task 1: Freeze The v3 Revision Grid And YAML Mirror

**Files:**
- Modify: `src/sfor_cl/runtime/revision_experiments.py`
- Modify: `configs/experiment/revision/main.yaml`
- Modify: `configs/experiment/revision/baseline_validation.yaml`
- Modify: `tests/unit/test_revision_protocol.py`
- Modify: `tests/unit/test_slice_runner.py`

**Interfaces:**
- Consumes: `compose_paper_config(overrides)` and existing `ExperimentCell` commands.
- Produces: `audit_faithful_main_grid(cells: tuple[ExperimentCell, ...]) -> dict[str, object]` and v3-only main/validation recipes.

- [ ] **Step 1: Write failing grid and mirror tests**

Add assertions that the main recipe has the exact ordered methods, v3 benchmark, two models, three orders, three seeds, `main_outcomes`, no probe overrides, and 18 cells per method. Parse both YAML mirrors and assert they match the Python axes, including all 16 main methods. Compose all 288 cells and assert rank 8, alpha 32, dropout 0.1, Q/V modules, one epoch, microbatch 1, accumulation 8, LR 1e-4, weight decay 0, constant scheduler, input 512, eval batch 4, max-new-tokens 50, free generation, official semantic labels, official train caps, and 7,600 test rows.

- [ ] **Step 2: Verify RED**

Run:

```powershell
python -m pytest tests/unit/test_revision_protocol.py tests/unit/test_slice_runner.py -q
```

Expected: failures identify `standard_cl_4`, missing `inc_lora`/`mature_sfor` in `main.yaml`, and stale slice filters.

- [ ] **Step 3: Implement the minimal v3 grid**

Set main and validation benchmark axes to `official_cl_benchmark_v3`; update both YAML mirrors; add a pure grid auditor that rejects any axis mismatch, duplicate cell ID, non-v3 protocol, non-288 count, or duplicate method row. Keep other revision recipes unchanged unless a test proves they are part of the v3 main/validation contract.

- [ ] **Step 4: Verify GREEN**

Run the same targeted pytest command and require zero failures.

- [ ] **Step 5: Commit the grid unit**

```powershell
git add src/sfor_cl/runtime/revision_experiments.py configs/experiment/revision/main.yaml configs/experiment/revision/baseline_validation.yaml tests/unit/test_revision_protocol.py tests/unit/test_slice_runner.py
git commit -m "fix: migrate revision grid to faithful v3"
```

### Task 2: Bind Validation Selection Lock Schema 2

**Files:**
- Modify: `src/sfor_cl/runtime/validation_selection.py`
- Modify: `src/sfor_cl/config/schema.py`
- Modify: `scripts/build_validation_selection.py`
- Modify: `scripts/run_revision_slice.py`
- Modify: `tests/unit/test_protocol_audit.py`
- Modify: `tests/unit/test_slice_runner.py`

**Interfaces:**
- Consumes: completed validation `resolved_config.yaml`, `manifest.json`, `metrics/summary.json`, split metadata, and a deployment identity JSON object.
- Produces: `build_validation_selection_lock(runs_root, lock_path, *, deployment_identity) -> dict`, `_validated_lock(lock_path, cells) -> dict`, and `apply_validation_selection_lock(cells, lock_path) -> tuple[ExperimentCell, ...]`.

- [ ] **Step 1: Write failing schema-2 tests**

Create realistic candidate artifacts for all ten selected methods and assert the lock records schema 2, `official_cl_benchmark_v3`, protocol hash, asset manifest hash, split kind/seed/fraction/hash/task counts, source deployment identity, per-method selection mode/candidate/config hash/overrides, and target method-config hash. Add rejection tests for schema 1, old benchmark, changed protocol or asset hash, inconsistent split metadata, altered deployment identity, noncanonical overrides, and a lock applied to cells with a different contract.

- [ ] **Step 2: Verify RED**

Run:

```powershell
python -m pytest tests/unit/test_protocol_audit.py tests/unit/test_slice_runner.py -q
```

Expected: schema-1 acceptance and missing contract fields fail the new assertions.

- [ ] **Step 3: Implement schema 2 and main-cell binding**

Resolve each validation candidate and target main cell through `compose_paper_config`; compare benchmark/protocol/asset/split/deployment fields before selection; serialize deterministic contract objects; compute method hashes from resolved method configs; and inject lock audit fields into main overrides. Extend `ExperimentConfig` only with fields needed to preserve the lock identity in resolved configs and manifests. Keep a missing lock as a hard `FileNotFoundError`.

- [ ] **Step 4: Verify GREEN**

Run the targeted selection and slice tests and require zero failures.

- [ ] **Step 5: Commit the selection unit**

```powershell
git add src/sfor_cl/runtime/validation_selection.py src/sfor_cl/config/schema.py scripts/build_validation_selection.py scripts/run_revision_slice.py tests/unit/test_protocol_audit.py tests/unit/test_slice_runner.py
git commit -m "fix: bind validation selection to v3 contract"
```

### Task 3: Aggregate Main Results By Seed Then Order

**Files:**
- Modify: `src/sfor_cl/reporting/aggregate.py`
- Modify: `src/sfor_cl/reporting/revision.py`
- Modify: `tests/unit/test_revision_reporting.py`
- Modify: `tests/unit/test_reporting.py`

**Interfaces:**
- Consumes: complete v3 cell rows with model, method, order, seed, protocol identity, AA/LA/BWT/FM, invalid counts/rates, full task matrix, provenance, task resources, and hardware/evaluation resources.
- Produces: `aggregate_main_table(rows: Iterable[dict[str, Any]]) -> tuple[dict[str, Any], ...]` with `order_1`, `order_2`, `order_3`, and `avg` metric summaries per model/method.

- [ ] **Step 1: Write failing aggregation tests**

Build synthetic rows for three orders and seeds 42/2026/38. Assert each order contains mean and sample standard deviation for AA, LA, BWT, FM, invalid count, and invalid rate; assert Avg equals the arithmetic mean of the three order means. Add hard-error tests for duplicate seed cells, missing seeds/orders, pooled nine-cell behavior, nonfinite metrics, incomplete matrices, protocol/asset mismatches, and missing required resource evidence.

- [ ] **Step 2: Verify RED**

Run:

```powershell
python -m pytest tests/unit/test_revision_reporting.py tests/unit/test_reporting.py -q
```

Expected: the missing complete main-table aggregator causes failures while existing per-cell rendering remains green.

- [ ] **Step 3: Implement strict hierarchical aggregation**

Validate cell uniqueness and identities first. Reuse `statistics.mean` and `statistics.stdev` for three-seed summaries, retain per-cell resource evidence, and build Avg only from the three stored order means. Do not change `main_table_rows` compatibility behavior for existing report consumers.

- [ ] **Step 4: Verify GREEN**

Run the targeted reporting tests and require zero failures.

- [ ] **Step 5: Commit the reporting unit**

```powershell
git add src/sfor_cl/reporting/aggregate.py src/sfor_cl/reporting/revision.py tests/unit/test_revision_reporting.py tests/unit/test_reporting.py
git commit -m "feat: aggregate faithful main table by order"
```

### Task 4: Produce A Deterministic Committed-Tree Deployment

**Files:**
- Create: `scripts/package_committed_source.py`
- Create: `tests/unit/test_committed_deployment.py`
- Modify: `.gitignore`

**Interfaces:**
- Consumes: repository path, exact commit SHA, output archive path, and deployment metadata path.
- Produces: a tar archive containing only tracked files plus a deterministic manifest and a `DEPLOYMENT.json` template with commit SHA, tree SHA, archive SHA-256, timestamp field, and sorted path/hash/size records.

- [ ] **Step 1: Write failing package tests**

Create a temporary Git repository with tracked source and ignored runtime directories. Assert packaging uses `git ls-tree` and `git show` content from the requested commit rather than dirty working-tree bytes; excludes `.git`, untracked runs/logs/data/model files; sorts manifest entries; hashes every extracted file; and emits commit/tree/archive identities that can be independently recomputed.

- [ ] **Step 2: Verify RED**

Run:

```powershell
python -m pytest tests/unit/test_committed_deployment.py -q
```

Expected: import failure because `scripts/package_committed_source.py` does not exist.

- [ ] **Step 3: Implement deterministic packaging**

Read the committed file list and blob bytes from Git, reject symlinks and submodules, create a stable tar stream with normalized uid/gid/mode/mtime, calculate the archive SHA-256, and emit canonical JSON metadata. Place generated deployment artifacts under an ignored local deployment directory.

- [ ] **Step 4: Verify GREEN**

Run the deployment unit test and require zero failures.

- [ ] **Step 5: Commit the deployment unit**

```powershell
git add .gitignore scripts/package_committed_source.py tests/unit/test_committed_deployment.py
git commit -m "feat: package exact committed deployment"
```

### Task 5: Verify, Commit, Deploy, And Stop

**Files:**
- Verify: all tracked source, configuration, tests, and documentation.
- Create locally ignored: deployment archive and generated deployment metadata.
- Create remotely: `/home/znsoft/my_first_formal_repo_faithful_v1/DEPLOYMENT.json`.

**Interfaces:**
- Consumes: exact final local commit and remote workspace path.
- Produces: matching local/remote deployment identity plus remote test and dry-run logs; starts no experiments.

- [ ] **Step 1: Run complete local static and dry-run verification**

```powershell
python -m pytest -q
uvx ruff check .
git diff --check
python scripts/run_revision_slice.py --recipe main
```

Audit the dry-run output programmatically and require `selected_cells=288`, 18 cells for every approved method, complete model/order/seed axes, v3 benchmark, and composed faithful protocol values.

- [ ] **Step 2: Commit any verification-only corrections**

Stage only files belonging to this plan, inspect `git diff --cached`, and create a focused correction commit if verification required changes. Require `git status --short` to contain no tracked changes before packaging.

- [ ] **Step 3: Package and upload the exact commit**

Generate the archive from `git rev-parse HEAD`, upload it to a new temporary remote path, verify its SHA-256, and extract only its tracked members into `/home/znsoft/my_first_formal_repo_faithful_v1`. Never remove or replace runtime directories. Write `DEPLOYMENT.json` only after all remote tracked-file hashes match.

- [ ] **Step 4: Run remote verification without launching cells**

Using `/home/znsoft/office/office_env/bin/python`, run the full pytest suite and the main dry-run from the deployed workspace. Save output under a new deployment verification log path and assert the same exact 288-cell v3 contract.

- [ ] **Step 5: Report and stop**

Report local commit/tree/archive hashes, remote `DEPLOYMENT.json` and verification-log absolute paths, test counts, and dry-run audit. Explicitly state that zero validation, gate, or main training cells were launched, then stop for the separate review window.

