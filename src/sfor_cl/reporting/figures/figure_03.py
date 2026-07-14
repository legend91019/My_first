from pathlib import Path
from typing import Any

from sfor_cl.reporting.figures.common import FigureSpec, render_spec

SPEC = FigureSpec(
    3,
    "Scaling-forgetting landscape",
    "classification_scale_depth",
    "epochs",
    "fm",
    panel="model",
    kind="heatmap",
    x_label="Training epochs",
    y_label="Forgetting",
)
REQUIRED_COLUMNS = SPEC.required_columns


def render(rows: list[dict[str, Any]], stem: Path) -> tuple[Path, Path]:
    return render_spec(rows, SPEC, stem)
