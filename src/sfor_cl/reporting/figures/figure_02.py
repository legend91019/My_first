from pathlib import Path
from typing import Any

from sfor_cl.reporting.figures.common import FigureSpec, render_spec

SPEC = FigureSpec(
    2,
    "Microscopic optimization dynamics",
    "micro_dynamics",
    "optimizer_step",
    "a_norm",
    panel="model",
    x_label="Optimizer step",
    y_label="LoRA A Frobenius norm",
)
REQUIRED_COLUMNS = SPEC.required_columns


def render(rows: list[dict[str, Any]], stem: Path) -> tuple[Path, Path]:
    return render_spec(rows, SPEC, stem)
