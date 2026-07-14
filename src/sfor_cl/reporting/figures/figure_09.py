from pathlib import Path
from typing import Any

from sfor_cl.reporting.figures.common import FigureSpec, render_spec

SPEC = FigureSpec(
    9,
    "Rank expansion and basis inflation",
    "lora_rank_ablation",
    "optimizer_step",
    "b_norm",
    series="rank",
    x_label="Optimizer step",
    y_label="LoRA B Frobenius norm",
)
REQUIRED_COLUMNS = SPEC.required_columns


def render(rows: list[dict[str, Any]], stem: Path) -> tuple[Path, Path]:
    return render_spec(rows, SPEC, stem)
