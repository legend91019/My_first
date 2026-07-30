import argparse
import sys
from pathlib import Path

from sfor_cl.runtime.slice_runner import build_command, run_cells, select_cells
from sfor_cl.runtime.validation_selection import apply_validation_selection_lock


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a filtered revision recipe with resumable logs."
    )
    parser.add_argument("--recipe", default="main")
    parser.add_argument("--model")
    parser.add_argument("--benchmark")
    parser.add_argument("--method")
    parser.add_argument("--order")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--python", dest="python_executable", default=sys.executable)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--runs-root", type=Path, default=Path("runs"))
    parser.add_argument("--logs-root", type=Path, default=Path("logs"))
    parser.add_argument(
        "--selection-lock",
        type=Path,
        default=Path("reports/validation_selection.json"),
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="run cells; without this flag only print the selected commands",
    )
    return parser


def prepare_execution_cells(recipe: str, cells: tuple, lock_path: Path) -> tuple:
    if recipe.removeprefix("revision/") in {"main", "fixed_total_rank"}:
        return apply_validation_selection_lock(cells, lock_path)
    return cells


def main() -> int:
    args = build_parser().parse_args()
    cells = select_cells(
        args.recipe,
        model=args.model,
        benchmark=args.benchmark,
        method=args.method,
        order=args.order,
        seed=args.seed,
    )
    print(f"selected_cells={len(cells)}")
    if not args.execute:
        for cell in cells:
            print(" ".join(build_command(cell, args.python_executable)))
        return 0
    cells = prepare_execution_cells(args.recipe, cells, args.selection_lock)
    run_cells(
        cells,
        python_executable=args.python_executable,
        project_root=args.project_root,
        runs_root=args.runs_root,
        logs_root=args.logs_root,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
