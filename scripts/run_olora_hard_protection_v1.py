"""Dry-run, train, or evaluate the O-LoRA hard-protection cohorts."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from typing import Any

from sfor_cl.config.presets import compose_paper_config
from sfor_cl.runtime.manifest import atomic_json, config_hash, stable_run_id
from sfor_cl.runtime.slice_runner import build_command, run_cells, select_cells
from sfor_cl.runtime.validation_selection import (
    apply_deployment_identity,
    load_deployment_identity,
)

RECIPES = {
    "bridge": "olora_hard_protection_bridge_v1",
    "formal": "olora_hard_protection_v1",
}
DEFAULT_RUNS = {
    "bridge": Path("runs/revision/olora_hard_protection_bridge_v1_20260906"),
    "formal": Path("runs/revision/olora_hard_protection_v1_20260906"),
}
DEFAULT_LOGS = {
    "bridge": Path("logs/revision/olora_hard_protection_bridge_v1_20260906"),
    "formal": Path("logs/revision/olora_hard_protection_v1_20260906"),
}


def build_cell_manifest(cells: tuple[Any, ...], output_root: Path) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    for cell in cells:
        overrides = cell.command().split()[4:]
        overrides.append(f"experiment.output_root={output_root.as_posix()}")
        resolved = asdict(compose_paper_config(overrides))
        records.append(
            {
                "cell_id": cell.cell_id,
                "method": cell.method,
                "order": cell.order,
                "seed": cell.seed,
                "run_id": stable_run_id(resolved),
                "config_hash": config_hash(resolved),
                "resolved_config": resolved,
            }
        )
    digest = sha256(
        json.dumps(records, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return {
        "schema_version": 1,
        "recipe": cells[0].recipe if cells else None,
        "cell_count": len(records),
        "cells_sha256": digest,
        "cells": records,
    }


def write_cell_manifest(path: Path, manifest: dict[str, Any]) -> None:
    if path.is_file():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != manifest:
            raise RuntimeError(f"refusing to replace different cell manifest: {path}")
        return
    atomic_json(path, manifest)


def prepare_launch(
    phase: str,
    identity: dict[str, str],
    output_root: Path,
    *,
    method: str | None,
    order: str | None,
    seed: int | None,
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    all_cells = apply_deployment_identity(select_cells(RECIPES[phase]), identity)
    selected = tuple(
        cell
        for cell in all_cells
        if (method is None or cell.method == method)
        and (order is None or cell.order == order)
        and (seed is None or cell.seed == seed)
    )
    if not selected:
        raise ValueError("launch filters selected no O-LoRA hard-protection cells")
    return selected, build_cell_manifest(all_cells, output_root)


def _find_run_roots(
    runs_root: Path, manifest: dict[str, Any], cell_ids: set[str]
) -> tuple[tuple[Path, str], ...]:
    expected = {
        cell["cell_id"]: cell
        for cell in manifest["cells"]
        if cell["cell_id"] in cell_ids
    }
    found: dict[str, tuple[Path, str]] = {}
    if runs_root.is_dir():
        for config_path in runs_root.glob("*/resolved_config.yaml"):
            try:
                resolved = json.loads(config_path.read_text(encoding="utf-8"))
                run_manifest = json.loads(
                    config_path.with_name("manifest.json").read_text(encoding="utf-8")
                )
            except (OSError, json.JSONDecodeError):
                continue
            cell_id = resolved.get("experiment", {}).get("cell_id")
            target = expected.get(cell_id)
            if target is None:
                continue
            if (
                config_hash(resolved) != target["config_hash"]
                or run_manifest.get("config_hash") != target["config_hash"]
            ):
                raise RuntimeError(f"run config differs for {cell_id}")
            if cell_id in found:
                raise RuntimeError(f"multiple run directories found for {cell_id}")
            found[cell_id] = (config_path.parent, str(run_manifest.get("status", "")))
    missing = sorted(set(expected) - set(found))
    if missing:
        raise RuntimeError(f"missing run directories for cells: {missing}")
    return tuple(
        found[cell["cell_id"]]
        for cell in manifest["cells"]
        if cell["cell_id"] in cell_ids
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Launch the bridge or 12-cell O-LoRA hard-protection cohort."
    )
    parser.add_argument("--phase", choices=tuple(RECIPES), default="bridge")
    parser.add_argument("--action", choices=("train", "evaluate"), default="train")
    parser.add_argument("--method")
    parser.add_argument("--order")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--python", dest="python_executable", default=sys.executable)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--runs-root", type=Path)
    parser.add_argument("--logs-root", type=Path)
    parser.add_argument(
        "--deployment-record", type=Path, default=Path("DEPLOYMENT.json")
    )
    parser.add_argument("--manifest-output", type=Path)
    parser.add_argument("--execute", action="store_true")
    return parser


def main() -> int:
    args = _parser().parse_args()
    runs_root = args.runs_root or DEFAULT_RUNS[args.phase]
    logs_root = args.logs_root or DEFAULT_LOGS[args.phase]
    if args.action == "train" and not args.execute and args.manifest_output is None:
        cells = select_cells(
            RECIPES[args.phase],
            method=args.method,
            order=args.order,
            seed=args.seed,
        )
        print(f"selected_cells={len(cells)}")
        for cell in cells:
            print(" ".join(build_command(cell, args.python_executable, runs_root)))
        return 0

    identity = load_deployment_identity(args.deployment_record)
    cells, manifest = prepare_launch(
        args.phase,
        identity,
        runs_root,
        method=args.method,
        order=args.order,
        seed=args.seed,
    )
    if args.manifest_output is not None:
        write_cell_manifest(args.manifest_output, manifest)
    print(f"selected_cells={len(cells)} cells_sha256={manifest['cells_sha256']}")

    if args.action == "train":
        if not args.execute:
            for cell in cells:
                print(" ".join(build_command(cell, args.python_executable, runs_root)))
            return 0
        run_cells(
            cells,
            python_executable=args.python_executable,
            project_root=args.project_root,
            runs_root=runs_root,
            logs_root=logs_root,
        )
        return 0

    runs = _find_run_roots(runs_root, manifest, {cell.cell_id for cell in cells})
    for (run_root, status), cell in zip(runs, cells, strict=True):
        if status == "complete":
            print(f"SKIP complete {cell.cell_id}")
            continue
        if status != "trained":
            raise RuntimeError(
                f"cell {cell.cell_id} has status {status!r}, not trained"
            )
        command = [
            args.python_executable,
            "scripts/evaluate_deferred_run.py",
            str(run_root),
            "--deployment-record",
            str(args.deployment_record),
        ]
        if not args.execute:
            print(" ".join(command))
            continue
        logs_root.mkdir(parents=True, exist_ok=True)
        log_path = logs_root / f"{cell.cell_id}.evaluation.log"
        with log_path.open("a", encoding="utf-8") as stream:
            result = subprocess.run(
                command,
                cwd=args.project_root,
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=False,
            )
        if result.returncode != 0:
            raise RuntimeError(f"evaluation failed for {cell.cell_id}; see {log_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
