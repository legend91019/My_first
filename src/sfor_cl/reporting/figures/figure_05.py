from pathlib import Path
from typing import Any

from sfor_cl.reporting.figures.common import FigureSpec, render_spec

SPEC = FigureSpec(
    5,
    "Long-horizon representation stability",
    "long_horizon_15",
    "stage",
    "representation_similarity",
    x_label="Task stage",
    y_label="Representation drift similarity",
)
REQUIRED_COLUMNS = SPEC.required_columns


def render(rows: list[dict[str, Any]], stem: Path) -> tuple[Path, Path]:
    return render_spec(rows, SPEC, stem)
