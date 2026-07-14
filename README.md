# SFOR Continual-Learning Reproduction

Clean-room, configuration-driven reproduction of **On the Instability of
Orthogonal LoRA in Continual Learning**. The repository implements SeqFT, EWC,
Base SVD, O-LoRA, SFOR, Mature SFOR, and SD-LoRA through one continual-training
engine. Historical scripts and results are not runtime inputs.

## What Is Reproduced

- Five-task and fifteen-task classification suites
- Heterogeneous TRACE sequence
- Three paper seeds: 42, 2026, and 38
- Tables 1-19 and Figures 1-9 through named recipes
- Sample-level classification accuracy and task-specific TRACE metrics
- SFOR gradient projection/WRP and Mature-SFOR adaptive projection/bounded SOBE
- Strict run manifests, asset locks, raw predictions, score matrices, probes,
  checksums, three-seed aggregation, PDF/PNG figures, CSV/LaTeX tables

## Install

Python 3.10 or newer and a CUDA-enabled PyTorch environment are required for
full experiments.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,quantization]"
```

No model or dataset is downloaded during training. Prepare explicit assets:

```powershell
$env:HF_TOKEN = "your-hugging-face-token"
python model/download.py llama2_7b_hf
python model/verify.py llama2_7b_hf
python data/download.py ag_news --train-samples 2000 --test-samples 500
python data/verify.py ag_news
```

LLaMA-2 requires prior acceptance of Meta's license. Qwen aliases do not need
the token for public snapshots. See [model/README.md](model/README.md) and
[data/README.md](data/README.md).

## Inspect Before Running

Resolve one experiment without loading Torch:

```powershell
python -m sfor_cl.cli run model=qwen2_5_3b_instruct method=mature_sfor benchmark=trace seed=2026 --dry-run
```

Audit the entire paper grid:

```powershell
python -m sfor_cl.cli reproduce experiment=paper/all --verify-only
python -m sfor_cl.cli reproduce experiment=paper/all --dry-run > run_plan.json
```

The registry expands into auditable run cells directly from paper axes. Run a
prepared cell by removing `--dry-run`. Every real run writes to
`runs/<run_id>/` and refuses an incompatible resume.

## Plotting

Figures are programs, not copied images or historical coordinates:

```powershell
python plotting/plot.py 2 --runs runs --output reports/figures
```

Figure 1 uses maintained diagram geometry. Figures 2-9 read only standardized
new metrics and Parquet probes. Missing seeds, columns, or required run cells
are hard errors.

## Verification

```powershell
python -m ruff format --check .
python -m ruff check .
python -m mypy src
python -m pytest -m "not gpu" -q
python -m sfor_cl.cli reproduce experiment=paper/all --verify-only
python -m build
```

Repository/software coverage and full numerical reproduction are different
claims. The non-GPU suite verifies structure, formulas, invariants, plotting,
and dry-run coverage. Numerical paper values require running the declared GPU
grid and are not claimed merely because these checks pass. See
[docs/reproduction.md](docs/reproduction.md).
