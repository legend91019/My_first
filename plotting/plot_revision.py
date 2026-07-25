import argparse
from pathlib import Path

from sfor_cl.reporting.load import load_probe_rows
from sfor_cl.reporting.revision import (
    attach_intransigence,
    load_reference_runs,
    load_revision_runs,
    load_stage_probe_rows,
)
from sfor_cl.reporting.revision_figures import (
    render_mechanism_figure,
    render_stability_plasticity_figures,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Render revised-paper figures from standardized run outputs"
    )
    parser.add_argument("figure", choices=("stability-plasticity", "mechanism"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, default=Path("reports/revision/figures"))
    args = parser.parse_args()
    if args.figure == "stability-plasticity":
        runs = [
            row
            for row in load_revision_runs(args.runs)
            if row["experiment"] == "revision/main"
        ]
        references = [
            row
            for row in load_reference_runs(args.runs)
            if row["experiment"] == "revision/references"
            and row["reference_type"] == "single_task_lora"
        ]
        rows = attach_intransigence(runs, references)
        outputs = render_stability_plasticity_figures(
            rows, args.output / "stability_plasticity"
        )
    else:
        step_rows = [
            row
            for row in load_probe_rows(args.runs)
            if row["experiment"] == "revision/mechanism"
        ]
        stage_rows = [
            row
            for row in load_stage_probe_rows(args.runs)
            if row["experiment"] == "revision/mechanism"
        ]
        outputs = render_mechanism_figure(
            step_rows, stage_rows, args.output / "mechanism"
        )
    print("\n".join(str(path) for path in outputs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
