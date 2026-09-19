import argparse
import sys
from pathlib import Path

from sfor_cl.runtime.slice_runner import build_command, run_cells, select_cells
from sfor_cl.runtime.validation_selection import (
    apply_deployment_identity,
    apply_validation_selection_lock,
    load_deployment_identity,
)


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
        "--deployment-record",
        type=Path,
        default=Path("DEPLOYMENT.json"),
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="run cells; without this flag only print the selected commands",
    )
    return parser


def prepare_execution_cells(
    recipe: str,
    cells: tuple,
    lock_path: Path,
    deployment_record_path: Path,
) -> tuple:
    normalized = recipe.removeprefix("revision/")
    deployment_only = {
        "mechanism_trace_v1",
        "projected_ablation_v1",
        "olora_ablation_v1",
        "olora_ablation_v2",
        "olora_bsr_clean_v1",
        "olora_component_trace_v1",
        "olora_component_family_trace_completion_v1",
        "olora_component_ablation_completion_v1",
        "olora_component_ablation_v1",
        "olora_hard_protection_v1",
        "olora_hard_protection_bridge_v1",
        "qwen3_mmlu_hard_training_v1",
        "sfor_family_trace_v1",
        "rank_ablation_v1",
        "qwen3_scaling_v1",
        "second_backbone_order1_v1",
        "second_backbone_order1_v2",
    }
    if normalized not in {
        "main",
        "fixed_total_rank",
        "baseline_validation",
        *deployment_only,
    }:
        return cells
    identity = load_deployment_identity(deployment_record_path)
    if normalized in deployment_only:
        return apply_deployment_identity(cells, identity)
    if normalized == "baseline_validation":
        return apply_deployment_identity(cells, identity)
    if normalized in {"main", "fixed_total_rank"}:
        return apply_validation_selection_lock(
            cells, lock_path, deployment_identity=identity
        )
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
    cells = prepare_execution_cells(
        args.recipe, cells, args.selection_lock, args.deployment_record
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
