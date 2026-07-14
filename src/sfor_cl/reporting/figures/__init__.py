from importlib import import_module
import os
from pathlib import Path
from typing import Any


def render_figure(number: int, rows: list[dict[str, Any]], stem: Path) -> tuple[Path, Path]:
    if not 1 <= number <= 9:
        raise ValueError("paper figure number must be in 1..9")
    os.environ.setdefault("MPLBACKEND", "Agg")
    if os.name == "nt":
        os.environ.setdefault("WINDIR", os.environ.get("SystemRoot", "C:\\Windows"))
    module = import_module(f"sfor_cl.reporting.figures.figure_{number:02d}")
    return module.render(rows, stem)
