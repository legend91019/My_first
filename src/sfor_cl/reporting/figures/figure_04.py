from pathlib import Path
from typing import Any

from sfor_cl.reporting.figures.common import FigureSpec, render_spec

SPEC = FigureSpec(
    4,
    "Long-horizon average accuracy",
    "long_horizon_15",
    "stage",
    "aa",
    x_label="Task stage",
    y_label="Average accuracy",
)
REQUIRED_COLUMNS = SPEC.required_columns


def render(rows: list[dict[str, Any]], stem: Path) -> tuple[Path, Path]:
    return render_spec(rows, SPEC, stem)
