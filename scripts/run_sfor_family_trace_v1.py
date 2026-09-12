"""Run or dry-run the matched Projected/SFOR mechanism-trace cohort."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from sfor_cl.runtime.slice_runner import build_command, run_cells, select_cells
from sfor_cl.runtime.validation_selection import (
    apply_deployment_identity,
    load_deployment_identity,
)

RECIPE = "sfor_family_trace_v1"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the 12-cell Qwen3-8B Projected/SFOR mechanism cohort."
    )
    parser.add_argument("--method")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--python", dest="python_executable", default=sys.executable)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=Path("runs/revision/sfor_family_trace_v1_20260828"),
    )
    parser.add_argument(
        "--logs-root",
        type=Path,
        default=Path("logs/revision/sfor_family_trace_v1_20260828"),
    )
    parser.add_argument(
        "--deployment-record", type=Path, default=Path("DEPLOYMENT.json")
    )
    parser.add_argument("--execute", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    cells = select_cells(RECIPE, method=args.method, seed=args.seed)
    if not args.execute:
        print(f"selected_cells={len(cells)}")
        for cell in cells:
            print(
                " ".join(
                    build_command(
                        cell,
                        args.python_executable,
                        output_root=args.runs_root,
                    )
                )
            )
        return 0
    identity = load_deployment_identity(args.deployment_record)
    cells = apply_deployment_identity(cells, identity)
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
