import argparse
import json
from pathlib import Path

from sfor_cl.runtime.validation_selection import build_validation_selection_lock


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build the audited main-table hyperparameter selection lock."
    )
    parser.add_argument("--runs-root", type=Path, default=Path("runs"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/validation_selection.json"),
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    lock = build_validation_selection_lock(args.runs_root, args.output)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "schema_version": lock["schema_version"],
                "benchmark": lock["benchmark"],
                "method_count": len(lock["methods"]),
                "validation_split_hash": lock["validation_split_hash"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
