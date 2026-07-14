from pathlib import Path
from typing import Any

from sfor_cl.reporting.figures.common import FigureSpec, render_spec

SPEC = FigureSpec(
    9,
    "LoRA rank ablation",
    "lora_rank_ablation",
    "rank",
    "fm",
    x_label="Initial LoRA rank",
    y_label="Forgetting",
)
REQUIRED_COLUMNS = SPEC.required_columns


def render(rows: list[dict[str, Any]], stem: Path) -> tuple[Path, Path]:
    return render_spec(rows, SPEC, stem)
