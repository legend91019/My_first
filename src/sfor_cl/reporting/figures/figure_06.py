from pathlib import Path
from typing import Any

from sfor_cl.reporting.figures.common import FigureSpec, render_spec

SPEC = FigureSpec(
    6,
    "Orthogonal subspace budget",
    "orthogonal_budget",
    "k_layer",
    "fm",
    panel="model",
    x_label="Protected dimensions",
    y_label="Forgetting",
)
REQUIRED_COLUMNS = SPEC.required_columns


def render(rows: list[dict[str, Any]], stem: Path) -> tuple[Path, Path]:
    return render_spec(rows, SPEC, stem)
