import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from sfor_cl.config.presets import compose_paper_config
from sfor_cl.methods.registry import create_method
from sfor_cl.reporting.mechanism_trace import PAPER_EXCLUDED_METHODS
from sfor_cl.runtime.manifest import atomic_json, config_hash
from sfor_cl.runtime.revision_experiments import (
    expand_mechanism_trace_v1,
    expand_olora_ablation_v1,
    expand_projected_ablation_v1,
)


def _compose(cell: Any) -> Any:
    return compose_paper_config(cell.command().split()[4:])


def _shared_protocol(config: Any) -> dict[str, Any]:
    method = config.method
    return {
        "model": asdict(config.model),
        "benchmark": asdict(config.benchmark),
        "trainer": asdict(config.trainer),
        "evaluation": asdict(config.evaluation),
        "probe": asdict(config.probe),
        "shared_lora": {
            "rank": method.rank,
            "alpha": method.alpha,
            "dropout": method.dropout,
            "target_modules": method.target_modules,
        },
    }


def audit_new_experiment_cells() -> dict[str, Any]:
    mechanism = expand_mechanism_trace_v1()
    ablation = expand_projected_ablation_v1()
    olora_ablation = expand_olora_ablation_v1()
    cells = (*mechanism, *ablation, *olora_ablation)
    configs = [_compose(cell) for cell in cells]
    methods = {cell.method for cell in cells}
    behavior: dict[str, dict[str, Any]] = {}
    for config in configs:
        strategy = create_method(config.method.name, config.method, seed=config.seed)
        explicit_factorial = config.method.name in {
            "projected_lora_wrp",
            "projected_lora_freeze_b",
        }
        behavior[config.method.name] = {
            "protects_b": bool(
                strategy.freeze_b
                if explicit_factorial
                else getattr(strategy, "protects_b", False)
            ),
            "projects_a": bool(
                strategy.gradient_projection
                if explicit_factorial
                else getattr(strategy, "projects_a", False)
            ),
            "applies_wrp": bool(
                strategy.wrp
                if explicit_factorial
                else getattr(strategy, "applies_wrp", False)
            ),
            "bsr_effective_weight": float(config.method.bsr_effective_weight),
        }
    report = {
        "schema_version": 1,
        "cell_count": len(cells),
        "mechanism_cells": len(mechanism),
        "ablation_cells": len(ablation),
        "olora_ablation_cells": len(olora_ablation),
        "unique_cell_ids": len({cell.cell_id for cell in cells}),
        "mechanism_max_tasks": sorted(
            {config.experiment.max_tasks for config in configs[: len(mechanism)]}
        ),
        "ablation_max_tasks": sorted(
            {
                config.experiment.max_tasks
                for config in configs[len(mechanism) : len(mechanism) + len(ablation)]
            }
        ),
        "olora_ablation_max_tasks": sorted(
            {
                config.experiment.max_tasks
                for config in configs[len(mechanism) + len(ablation) :]
            }
        ),
        "shared_protocol_hashes": sorted(
            {config_hash(_shared_protocol(config)) for config in configs}
        ),
        "asset_manifest_hashes": sorted(
            {config.experiment.asset_manifest_hash for config in configs}
        ),
        "protocol_hashes": sorted(
            {config.experiment.protocol_hash for config in configs}
        ),
        "paper_excluded_methods_present": sorted(methods & PAPER_EXCLUDED_METHODS),
        "behavior_signatures": behavior,
        "cell_ids": [cell.cell_id for cell in cells],
    }
    if report["cell_count"] != 24 or report["unique_cell_ids"] != 24:
        raise RuntimeError("mechanism release must contain exactly 24 unique cells")
    if len(report["shared_protocol_hashes"]) != 1:
        raise RuntimeError("mechanism release has mixed shared protocols")
    if report["paper_excluded_methods_present"]:
        raise RuntimeError("paper-excluded method entered the new release")
    if (
        report["mechanism_max_tasks"] != [2]
        or report["ablation_max_tasks"] != [None]
        or report["olora_ablation_max_tasks"] != [None]
    ):
        raise RuntimeError("mechanism/ablation task limits differ from the contract")
    if report["protocol_hashes"] != ["official_cl_benchmark_v3"]:
        raise RuntimeError("new release is not bound to faithful v3")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit the 21-cell mechanism release")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = audit_new_experiment_cells()
    if args.output is not None:
        atomic_json(args.output, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
