import argparse
from pathlib import Path

from sfor_cl.reporting.figures import render_figure
from sfor_cl.reporting.load import load_probe_rows, load_runs


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Regenerate a paper figure from standardized run outputs"
    )
    parser.add_argument("figure", type=int, choices=range(1, 10))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, default=Path("reports/figures"))
    args = parser.parse_args()
    rows = load_runs(args.runs) + load_probe_rows(args.runs)
    outputs = render_figure(
        args.figure, rows, args.output / f"figure_{args.figure:02d}"
    )
    print("\n".join(str(path) for path in outputs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
