import argparse
from pathlib import Path

from sfor_cl.reporting.coverage import require_cells
from sfor_cl.reporting.figures import render_figure
from sfor_cl.reporting.load import load_probe_rows, load_runs
from sfor_cl.runtime.experiments import expand_recipe

FIGURE_RECIPES = {
    2: "micro_dynamics",
    3: "classification_scale_depth",
    4: "long_horizon_15",
    5: "long_horizon_15",
    6: "orthogonal_budget",
    7: "extreme_scale_probes",
    8: "extreme_scale_probes",
    9: "lora_rank_ablation",
}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Regenerate a paper figure from standardized run outputs"
    )
    parser.add_argument("figure", type=int, choices=range(1, 10))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, default=Path("reports/figures"))
    args = parser.parse_args()
    rows = load_runs(args.runs) + load_probe_rows(args.runs)
    if args.figure != 1:
        expected = expand_recipe(FIGURE_RECIPES[args.figure])
        require_cells(expected, (str(row.get("cell_id", "")) for row in rows))
    outputs = render_figure(
        args.figure, rows, args.output / f"figure_{args.figure:02d}"
    )
    print("\n".join(str(path) for path in outputs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
