# Faithful Standard CL Protocol Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task with verification checkpoints.

**Goal:** Replace the legacy HF/numeric-label stress protocol with a locked official CL_Benchmark protocol, document baseline fidelity, and validate the first five baselines on Qwen3-4B/Order-1/seed-42 before any larger rerun.

**Architecture:** Add a new benchmark namespace and immutable asset manifest rather than modifying `standard_cl_4` or its runs. Keep official data preparation, prompt construction, label parsing, reporting, and run roots independently addressable by benchmark name and protocol hash. Add fidelity reports and targeted golden/invariant tests before using the existing slice runner for one-cell-at-a-time O-LoRA closure.

**Tech Stack:** Python 3.10+, dataclasses, PyYAML/JSONL, pytest, existing PyTorch/Transformers runner, Poppler `pdftotext`/`pypdf` for paper evidence, existing O-LoRA checkout.

## Global Constraints

- Never delete, overwrite, reset, or mix legacy `standard_cl_4` runs, logs, data, models, or manifests.
- New benchmark name, run namespace, log directory, and protocol/asset hashes are mandatory.
- Official data is read-only after ingestion; no test-reference-derived label vocabulary.
- Shared protocol is rank 8, q_proj/v_proj, 1 epoch, micro batch 1, accumulation 8, weight decay 0, constant scheduler, warmup 0, and common model/generation settings.
- Use only idle GPU 0 and GPU 3, at most one training cell per GPU, and stop expansion on the first anomalous cell.
- Projected LoRA + BSR is reported as SFOR, never as a second independent method.
- Do not launch the 288-cell grid without explicit user confirmation after the five-cell gate passes.

### Task 1: Freeze protocol evidence

**Files:**
- Create: `reports/protocol/standard_cl_protocol_matrix.md`
- Create: `reports/protocol/paper_text/` extracted text and page-index notes
- Inspect: `papers_need_to_read/标准实验设置参考/{O-LoRA,GORP,OLieRA,PS-LoRA,SLAO}.pdf`
- Inspect: `my_first_research/officially_benchmark/O_LoRA/O-LoRA/{README.md,configs,scripts,CL_Benchmark}`

- [ ] Extract each PDF with page numbers and record dataset order, seeds, aggregation, sample limits, prompt/options, generation, rank/targets, optimizer/scheduler, and method-specific values.
- [ ] Record official repository commit and exact code lines for O-LoRA data/prompt/evaluation/training behavior.
- [ ] Write a matrix with the required orders, seeds `(42, 2026, 38)`, per-order mean/std, and explicit paper-to-paper differences.
- [ ] Run a text search asserting the matrix contains all five papers, all three orders, all three seeds, and the forbidden legacy `amazon_polarity` substitution warning.

### Task 2: Add the official benchmark asset lock

**Files:**
- Create: `configs/benchmark/official_cl_4.yaml`
- Modify: `src/sfor_cl/config/schema.py`, `src/sfor_cl/config/presets.py`
- Modify: `src/sfor_cl/data/prepare.py`, `src/sfor_cl/data/formatters.py`
- Create: `data/official_cl_4/README.md`, `data/official_cl_4/manifest.json`, `data/official_cl_4/tasks/*.jsonl`
- Create: `scripts/import_official_cl_benchmark.py`, `scripts/verify_official_cl_benchmark.py`
- Test: `tests/unit/test_official_cl_benchmark.py`, `tests/unit/test_official_prompt.py`

- [ ] Import the official JSON/JSONL assets without modifying source rows; record source commit, SHA-256, row counts, train/test indices, and semantic labels.
- [ ] Define the four tasks and exact orders: DBpedia→Amazon→Yahoo→AG News; DBpedia→Amazon→AG News→Yahoo; Yahoo→Amazon→AG News→DBpedia.
- [ ] Encode Amazon’s five labels (`very negative`, `negative`, `neutral`, `positive`, `very positive`) and official semantic names for the other tasks in `TaskConfig.labels`.
- [ ] Implement the required prompt fields `Task`, `Dataset`, `Instruction`, `Option`, `Text`, `Answer`; make formatter output deterministic and test one golden example per task.
- [ ] Make preparation fail when counts, hashes, labels, or train/test disjointness differ from the manifest.

### Task 3: Make evaluation and reporting protocol-safe

**Files:**
- Modify: `src/sfor_cl/evaluation/parsers.py`, `src/sfor_cl/evaluation/metrics.py`
- Modify: `src/sfor_cl/training/runner.py`, `src/sfor_cl/reporting/aggregate.py`, `src/sfor_cl/reporting/revision.py`
- Modify: `src/sfor_cl/runtime/experiments.py`, `src/sfor_cl/runtime/slice_runner.py`
- Create: `tests/unit/test_official_label_vocabulary.py`, `tests/unit/test_order_seed_aggregation.py`

- [ ] Pass task-schema labels into every parser call and reject labels absent from that schema; never derive labels from test references.
- [ ] Require benchmark/protocol hash and resolved config hash in stable run IDs and skip checks; a stale complete manifest must not suppress a new protocol run.
- [ ] Aggregate AA/LA/BWT/FM by order first over the three seeds, then present `Order-1`, `Order-2`, `Order-3`, and `Avg`.
- [ ] Emit future task cells as NaN and require zero invalid/duplicate/ambiguous official-option outputs in gate checks.
- [ ] Add the SFOR alias so `projected_lora_bsr` is not emitted as a second method in reports or grids.

### Task 4: Produce baseline fidelity audits

**Files:**
- Create: `reports/baseline_fidelity/{seq_lora,inc_lora,replay_5pct,lwf,ewc,projected_lora,olora,n_lora,sd_lora,inflora,cl_lora,gorp,sfor,mature_sfor,olora_bsr,sd_lora_bsr}.md`
- Modify: `src/sfor_cl/methods/provenance.py`
- Test: `tests/unit/test_baseline_fidelity_docs.py`

- [ ] For each method record paper formula, official commit/source lines, block topology, A/B update and freeze scope, regularizers, optimizer/scheduler, teacher/Fisher/replay budgets, capacity growth, inference activation, task-ID usage, method hyperparameters, overhead counters, and every adaptation difference.
- [ ] Mark vision-derived InfLoRA/CL-LoRA as LLM adaptations and distinguish `pass`, `adapted`, `blocked`, and `fail`.
- [ ] Mark Projected LoRA + BSR as SFOR in provenance and report tables.
- [ ] Make the documentation test require all 16 filenames and mandatory headings.

### Task 5: Repair and test the first-run protocol

**Files:**
- Modify: `configs/trainer/*.yaml`, `configs/experiment/revision/*.yaml`, `src/sfor_cl/runtime/revision_experiments.py`
- Modify: `src/sfor_cl/training/checkpoint.py`, `src/sfor_cl/training/runner.py`, `src/sfor_cl/subspaces/features.py`
- Modify: `src/sfor_cl/models/block_mixture.py`, `src/sfor_cl/methods/sd_lora.py`, `src/sfor_cl/methods/bsr.py`
- Test: `tests/unit/test_protocol_hash.py`, `tests/unit/test_feature_resume.py`, `tests/unit/test_sd_lora_transition.py`, `tests/unit/test_sfor_alias.py`

- [ ] Restore collector samples/statistics at stage-boundary resume and add a three-task interrupted-vs-uninterrupted equivalence test.
- [ ] Preserve SD-LoRA transition function at promotion and freeze historical SD gates; cover gate gradients and blocked-subspace output invariants.
- [ ] Keep shared optimizer/scheduler and data settings identical across methods; record all capacity changes explicitly.
- [ ] Ensure old `standard_cl_4` manifests cannot satisfy the new benchmark’s completion check.

### Task 6: Run the five-cell O-LoRA closure

**Files:**
- Modify only new `configs/experiment/faithful_olora_gate.yaml` and `scripts/run_faithful_gate.py`
- Create: `logs/faithful_olora_gate/`, `runs/faithful_standard_cl_4/` at runtime only

- [ ] Run full pytest, official asset verification, golden prompt tests, and dry-run config checks first.
- [ ] Execute exactly one Qwen3-4B/order-1/seed-42 cell at a time in this order: `seq_lora`, `replay_5pct`, `lwf`, `ewc`, `olora`.
- [ ] After each cell verify four-stage matrix, summary formulas, invalid-option rate, finite loss/gradients/parameters, freeze invariants, steps, samples, wall/GPU time, peak memory, and auxiliary forwards.
- [ ] Stop immediately on any anomaly and write a root-cause note before continuing.

### Task 7: Gate expansion and bilingual handoff

**Files:**
- Create: `reports/faithful_standard_cl_gate_zh.md`, `reports/faithful_standard_cl_gate_en.md`
- Modify: `reports/protocol/standard_cl_protocol_matrix.md` with final hashes and absolute paths

- [ ] Include every executed cell’s AA/LA/BWT/FM, invalid-label rate, full matrix, resource counters, commit, log path, and result path.
- [ ] Report root causes of paper differences, not “model differs” alone.
- [ ] Recommend the next group only after all five gate cells pass; do not start groups A–C or the 288-cell grid without explicit confirmation.

