import argparse
from pathlib import Path

from sfor_cl.training.deferred_evaluator import run_deferred_evaluation


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate every saved stage of one deferred training run."
    )
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--deployment-record", type=Path, required=True)
    args = parser.parse_args()
    try:
        return run_deferred_evaluation(
            args.run_root.resolve(), args.deployment_record.resolve()
        )
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
