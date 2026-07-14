import json
import sys
from dataclasses import asdict

from sfor_cl.config.presets import compose_paper_config


def prepare_command(overrides: list[str], dry_run: bool) -> int:
    config = compose_paper_config(overrides)
    payload = {
        "model_command": f"python model/download.py {config.model.alias}",
        "data_commands": [
            f"python data/download.py {task.name} "
            f"--train-samples {task.train_samples} "
            f"--test-samples {task.test_samples}"
            for task in config.benchmark.tasks
        ],
    }
    if not dry_run:
        payload["note"] = (
            "Run the listed commands explicitly; preparation never hides "
            "network downloads."
        )
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def run_command(overrides: list[str], dry_run: bool) -> int:
    config = compose_paper_config(overrides)
    if dry_run:
        print(json.dumps(asdict(config), indent=2, sort_keys=True))
        return 0
    from sfor_cl.training.runner import run_experiment

    try:
        return run_experiment(config)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
