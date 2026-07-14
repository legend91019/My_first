from pathlib import Path
from typing import Any

from sfor_cl.reporting.figures.common import FigureSpec, render_spec

SPEC = FigureSpec(
    7,
    "32B scaling-buffer dynamics",
    "extreme_scale_probes",
    "optimizer_step",
    "b_norm",
    x_label="Optimizer step",
    y_label="LoRA B Frobenius norm",
)
REQUIRED_COLUMNS = SPEC.required_columns


def render(rows: list[dict[str, Any]], stem: Path) -> tuple[Path, Path]:
    return render_spec(rows, SPEC, stem)
