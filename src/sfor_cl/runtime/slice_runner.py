import json
import subprocess
from collections.abc import Iterable
from pathlib import Path

from sfor_cl.runtime.experiments import ExperimentCell
from sfor_cl.runtime.revision_experiments import expand_revision_recipe


def select_cells(
    recipe: str,
    *,
    model: str | None = None,
    benchmark: str | None = None,
    method: str | None = None,
    order: str | None = None,
    seed: int | None = None,
) -> tuple[ExperimentCell, ...]:
    cells = expand_revision_recipe(recipe)
    selected = tuple(
        cell
        for cell in cells
        if (model is None or cell.model == model)
        and (benchmark is None or cell.benchmark == benchmark)
        and (method is None or cell.method == method)
        and (order is None or cell.order == order)
        and (seed is None or cell.seed == seed)
    )
    if not selected:
        raise ValueError("slice filters selected no revision cells")
    return selected


def completed_cell_ids(runs_root: Path) -> set[str]:
    completed: set[str] = set()
    if not runs_root.is_dir():
        return completed
    for manifest_path in runs_root.glob("*/manifest.json"):
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("status") != "complete":
                continue
            resolved = json.loads(
                manifest_path.with_name("resolved_config.yaml").read_text(
                    encoding="utf-8"
                )
            )
            cell_id = resolved.get("experiment", {}).get("cell_id")
            if isinstance(cell_id, str) and cell_id:
                completed.add(cell_id)
        except (OSError, json.JSONDecodeError):
            continue
    return completed


def build_command(cell: ExperimentCell, python_executable: str) -> list[str]:
    original = cell.command().split()
    return [python_executable, *original[1:]]


def run_cells(
    cells: Iterable[ExperimentCell],
    *,
    python_executable: str,
    project_root: Path,
    runs_root: Path,
    logs_root: Path,
) -> tuple[str, ...]:
    completed = completed_cell_ids(runs_root)
    logs_root.mkdir(parents=True, exist_ok=True)
    skipped: list[str] = []
    for cell in cells:
        if cell.cell_id in completed:
            print(f"SKIP complete {cell.cell_id}")
            skipped.append(cell.cell_id)
            continue
        command = build_command(cell, python_executable)
        log_path = logs_root / f"{cell.cell_id}.log"
        print(f"RUN {cell.cell_id}: {' '.join(command)}")
        with log_path.open("a", encoding="utf-8") as stream:
            result = subprocess.run(
                command,
                cwd=project_root,
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=False,
            )
        if result.returncode != 0:
            raise RuntimeError(
                f"cell {cell.cell_id} failed with exit code {result.returncode}; "
                f"see {log_path}"
            )
    return tuple(skipped)
