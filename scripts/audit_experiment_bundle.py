"""Audit a revision experiment bundle without requiring checkpoint snapshots."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from sfor_cl.reporting.olora_hard import aggregate_olora_hard_protection
from sfor_cl.reporting.revision import load_revision_runs
from sfor_cl.runtime.manifest import config_hash
from sfor_cl.runtime.revision_experiments import expand_revision_recipe

MECHANISM_VARIANTS = {
    "mechanism_trace_v1",
    "projected_ablation_v1",
    "sfor_family_trace_v1",
    "olora_component_trace_v1",
    "olora_component_ablation_v1",
}
TRACE_COLUMNS = {
    "method",
    "seed",
    "stage",
    "local_step",
    "probe_manifest_hash",
    "effective_drift_norm",
    "old_subspace_drift_norm",
}


def _read_config(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        try:
            import yaml
        except ImportError as exc:
            raise ValueError(f"cannot parse {path}: install PyYAML") from exc
        payload = yaml.safe_load(text)
    if not isinstance(payload, dict):
        raise ValueError(f"{path} is not a mapping")
    return payload


def _cell_contract(cell: Any) -> dict[str, Any]:
    return {
        "cell_id": cell.cell_id,
        "model": cell.model,
        "benchmark": cell.benchmark,
        "method": cell.method,
        "order": cell.order,
        "seed": cell.seed,
        "variant": cell.variant,
    }


def _manifest_contract(cell: dict[str, Any]) -> dict[str, Any]:
    resolved = cell.get("resolved_config")
    if not isinstance(resolved, dict):
        raise ValueError("cell manifest entry lacks resolved_config")
    experiment = resolved.get("experiment", {})
    model = resolved.get("model", {})
    benchmark = resolved.get("benchmark", {})
    method = resolved.get("method", {})
    return {
        "cell_id": str(cell.get("cell_id")),
        "model": model.get("alias"),
        "benchmark": benchmark.get("name"),
        "method": cell.get("method", method.get("name")),
        "order": cell.get("order", benchmark.get("order")),
        "seed": cell.get("seed", resolved.get("seed")),
        "variant": experiment.get("variant"),
    }


def _load_cell_manifest(
    path: Path | None, recipe: str, expected_contracts: dict[str, dict[str, Any]]
) -> tuple[dict[str, dict[str, Any]], str]:
    if path is None:
        raise ValueError("definitive cell manifest is required")
    payload = _read_config(path)
    cells = payload.get("cells")
    if (
        payload.get("schema_version") != 1
        or payload.get("recipe") != recipe
        or payload.get("cell_count") != len(expected_contracts)
        or not isinstance(cells, list)
    ):
        raise ValueError("cell manifest header differs from the expected cohort")
    digest = hashlib.sha256(
        json.dumps(cells, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if payload.get("cells_sha256") != digest:
        raise ValueError("cell manifest digest differs")
    by_id = {str(cell.get("cell_id")): cell for cell in cells if isinstance(cell, dict)}
    if len(by_id) != len(cells):
        raise ValueError("cell manifest contains duplicate or invalid cell IDs")
    expected_axes = {
        (
            contract["model"],
            contract["benchmark"],
            contract["method"],
            contract["order"],
            contract["seed"],
            contract["variant"],
        )
        for contract in expected_contracts.values()
    }
    actual_axes = set()
    for cell in by_id.values():
        contract = _manifest_contract(cell)
        actual_axes.add(
            (
                contract["model"],
                contract["benchmark"],
                contract["method"],
                contract["order"],
                contract["seed"],
                contract["variant"],
            )
        )
    if actual_axes != expected_axes:
        raise ValueError("cell manifest does not contain the exact cohort axes")
    return by_id, digest


def _trace_errors(run: Path, config: dict[str, Any]) -> list[str]:
    variant = config.get("experiment", {}).get("variant")
    if variant not in MECHANISM_VARIANTS:
        return []
    errors: list[str] = []
    required = (
        run / "stages" / "stage_01" / "mechanism_anchor.safetensors",
        run / "probes" / "task2_steps.parquet",
        run / "probes" / "layers.parquet",
        run / "probes" / "probe_manifest.json",
    )
    errors.extend(
        f"missing artifact: {path.relative_to(run)}"
        for path in required
        if not path.is_file()
    )
    trace_path = run / "probes" / "task2_steps.parquet"
    if not trace_path.is_file():
        return errors
    try:
        import pandas as pd

        trace = pd.read_parquet(trace_path)
        missing = sorted(TRACE_COLUMNS - set(trace.columns))
        if missing:
            errors.append(f"trace missing columns: {missing}")
        expected_steps = list(range(0, 621, 10)) + [625]
        trace_steps = trace["local_step"].astype(int).tolist()
        if len(trace) != 64 or trace_steps != expected_steps:
            errors.append("trace must contain exactly 64 ordered points")
        numeric_columns = sorted(
            TRACE_COLUMNS
            - {"method", "seed", "stage", "local_step", "probe_manifest_hash"}
        )
        if (
            numeric_columns
            and not trace[numeric_columns]
            .apply(
                lambda column: column.map(
                    lambda value: (
                        value == value and value not in (float("inf"), float("-inf"))
                    )
                ).all()
            )
            .all()
        ):
            errors.append("trace contains non-finite metrics")
    except Exception as exc:
        errors.append(f"trace unreadable: {exc}")
    return errors


def audit_bundle(
    runs_root: Path, recipe: str, *, cell_manifest: Path | None = None
) -> dict[str, Any]:
    expected_cells = expand_revision_recipe(recipe)
    expected_contracts = {cell.cell_id: _cell_contract(cell) for cell in expected_cells}
    report: dict[str, Any] = {
        "recipe": recipe,
        "expected_cells": len(expected_cells),
        "cells": [],
        "missing_cells": [],
        "errors": [],
        "complete": False,
    }
    cohort: dict[str, dict[str, Any]] | None = None
    if recipe == "olora_hard_protection_v1":
        try:
            cohort, digest = _load_cell_manifest(
                cell_manifest, recipe, expected_contracts
            )
            report["cells_sha256"] = digest
            expected_contracts = {
                cell_id: _manifest_contract(cell) for cell_id, cell in cohort.items()
            }
        except (OSError, ValueError) as exc:
            report["errors"].append(f"cell manifest validation failed: {exc}")
    seen: set[str] = set()
    discovered: dict[str, tuple[Path, dict[str, Any], dict[str, Any]]] = {}
    for manifest_path in runs_root.glob("*/manifest.json"):
        config_path = manifest_path.with_name("resolved_config.yaml")
        if not config_path.is_file():
            continue
        try:
            manifest = _read_config(manifest_path)
            config = _read_config(config_path)
            configured_id = config.get("experiment", {}).get("cell_id")
            if isinstance(configured_id, str) and configured_id:
                discovered[configured_id] = (manifest_path.parent, manifest, config)
            method = config.get("method", {}).get("name")
            seed = config.get("seed")
            order = config.get("benchmark", {}).get("order")
            variant = config.get("experiment", {}).get("variant")
            if (
                isinstance(method, str)
                and isinstance(order, str)
                and isinstance(seed, int)
                and isinstance(variant, str)
            ):
                discovered[f"contract:{method}:{order}:{seed}:{variant}"] = (
                    manifest_path.parent,
                    manifest,
                    config,
                )
        except (OSError, ValueError, json.JSONDecodeError):
            continue
    for cell_id, cell in expected_contracts.items():
        discovered_run = discovered.get(cell_id) or discovered.get(
            "contract:"
            f"{cell['method']}:{cell['order']}:{cell['seed']}:{cell['variant']}"
        )
        run = discovered_run[0] if discovered_run else runs_root / cell_id
        entry: dict[str, Any] = {
            "cell_id": cell_id,
            "method": cell["method"],
            "seed": cell["seed"],
            "checkpoint_present": False,
        }
        manifest_path = run / "manifest.json"
        config_path = run / "resolved_config.yaml"
        if not manifest_path.is_file() or not config_path.is_file():
            report["missing_cells"].append(cell_id)
            continue
        seen.add(cell_id)
        try:
            manifest = (
                discovered_run[1] if discovered_run else _read_config(manifest_path)
            )
            config = discovered_run[2] if discovered_run else _read_config(config_path)
            entry["status"] = manifest.get("status")
            entry["checkpoint_present"] = any(run.glob("**/training_state.pt"))
            if manifest.get("status") != "complete":
                report["errors"].append(f"{cell_id}: status is not complete")
            if config.get("method", {}).get("name") != cell["method"]:
                report["errors"].append(f"{cell_id}: method metadata mismatch")
            if config.get("seed") != cell["seed"]:
                report["errors"].append(f"{cell_id}: seed metadata mismatch")
            if manifest.get("config_hash") != config_hash(config):
                report["errors"].append(f"{cell_id}: manifest/config hash mismatch")
            if cohort is not None:
                contract = cohort[cell_id]
                if run.name != contract.get("run_id"):
                    report["errors"].append(
                        f"{cell_id}: run ID differs from cell manifest"
                    )
                if config_hash(config) != contract.get("config_hash"):
                    report["errors"].append(
                        f"{cell_id}: config hash differs from cell manifest"
                    )
                if config != contract.get("resolved_config"):
                    report["errors"].append(
                        f"{cell_id}: resolved config differs from cell manifest"
                    )
            expected_contract = {
                "model": cell["model"],
                "benchmark": cell["benchmark"],
                "order": cell["order"],
                "method": cell["method"],
                "seed": cell["seed"],
                "variant": cell["variant"],
                "max_tasks": 2 if "trace" in str(cell["variant"]) else None,
            }
            actual_contract = {
                "model": config.get("model", {}).get("alias"),
                "benchmark": config.get("benchmark", {}).get("name"),
                "order": config.get("benchmark", {}).get("order"),
                "method": config.get("method", {}).get("name"),
                "seed": config.get("seed"),
                "variant": config.get("experiment", {}).get("variant"),
                "max_tasks": config.get("experiment", {}).get("max_tasks"),
            }
            for key, expected_value in expected_contract.items():
                actual_value = actual_contract.get(key)
                if expected_value is not None and actual_value != expected_value:
                    report["errors"].append(f"{cell_id}: {key} contract mismatch")
            method_config = config.get("method", {})
            if method_config.get("alpha") != 32 or method_config.get("dropout") != 0.1:
                report["errors"].append(f"{cell_id}: method alpha/dropout mismatch")
            for relative in ("metrics/summary.json", "metrics/task_score_matrix.csv"):
                if not (run / relative).is_file():
                    report["errors"].append(f"{cell_id}: missing artifact: {relative}")
            if not (run / "checksums.json").is_file():
                report["errors"].append(f"{cell_id}: missing artifact: checksums.json")
            report["errors"].extend(
                f"{cell_id}: {error}" for error in _trace_errors(run, config)
            )
        except Exception as exc:
            report["errors"].append(f"{cell_id}: audit error: {exc}")
        report["cells"].append(entry)
    manifest_count = len(list(runs_root.glob("*/manifest.json")))
    report["unexpected_run_count"] = max(0, manifest_count - len(seen))
    report["complete"] = not report["missing_cells"] and not report["errors"]
    if report["complete"] and recipe == "olora_hard_protection_v1":
        try:
            report["outcomes"] = aggregate_olora_hard_protection(
                load_revision_runs(runs_root)
            )
        except (KeyError, TypeError, ValueError) as exc:
            report["errors"].append(f"outcome aggregation failed: {exc}")
            report["complete"] = False
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--recipe", required=True)
    parser.add_argument("--cell-manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit_bundle(args.runs_root, args.recipe, cell_manifest=args.cell_manifest)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
