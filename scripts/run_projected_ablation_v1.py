import argparse
import sys
from pathlib import Path

from sfor_cl.runtime.slice_runner import build_command, run_cells, select_cells
from sfor_cl.runtime.validation_selection import (
    apply_deployment_identity,
    load_deployment_identity,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run projected_ablation_v1 cells")
    parser.add_argument("--method")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--python", dest="python_executable", default=sys.executable)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=Path("/diskd/znsoft/sfor_runs/projected_ablation_v1_20260819"),
    )
    parser.add_argument(
        "--logs-root",
        type=Path,
        default=Path("/diskd/znsoft/sfor_logs/projected_ablation_v1_20260819"),
    )
    parser.add_argument(
        "--deployment-record", type=Path, default=Path("DEPLOYMENT.json")
    )
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    cells = select_cells("projected_ablation_v1", method=args.method, seed=args.seed)
    if not args.execute:
        for cell in cells:
            print(" ".join(build_command(cell, args.python_executable, args.runs_root)))
        return 0
    cells = apply_deployment_identity(
        cells, load_deployment_identity(args.deployment_record)
    )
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
