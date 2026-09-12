import json
import subprocess
from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from sfor_cl.runtime.assets import file_sha256
from sfor_cl.runtime.experiments import ExperimentCell
from sfor_cl.runtime.manifest import config_hash
from sfor_cl.runtime.revision_experiments import expand_revision_recipe


def select_cells(
    recipe: str,
    *,
    model: str | None = None,
    benchmark: str | None = None,
    method: str | None = None,
    order: str | None = None,
    seed: int | None = None,
) -> tuple[ExperimentCell, ...]:
    cells = expand_revision_recipe(recipe)
    selected = tuple(
        cell
        for cell in cells
        if (model is None or cell.model == model)
        and (benchmark is None or cell.benchmark == benchmark)
        and (method is None or cell.method == method)
        and (order is None or cell.order == order)
        and (seed is None or cell.seed == seed)
    )
    if not selected:
        raise ValueError("slice filters selected no revision cells")
    return selected


def completed_cell_ids(
    runs_root: Path,
    cells: Iterable[ExperimentCell] | None = None,
    *,
    output_root: Path | None = None,
) -> set[str]:
    completed: set[str] = set()
    if not runs_root.is_dir():
        return completed
    expected: dict[str, dict[str, Any]] | None = None
    if cells is not None:
        from sfor_cl.config.presets import compose_paper_config

        expected = {}
        for cell in cells:
            overrides = cell.command().split()[4:]
            if output_root is not None:
                overrides = _replace_override(
                    overrides,
                    "experiment.output_root",
                    f"experiment.output_root={output_root.as_posix()}"
                )
            expected[cell.cell_id] = asdict(compose_paper_config(overrides))
    for manifest_path in runs_root.glob("*/manifest.json"):
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            resolved = json.loads(
                manifest_path.with_name("resolved_config.yaml").read_text(
                    encoding="utf-8"
                )
            )
            cell_id = resolved.get("experiment", {}).get("cell_id")
            if not isinstance(cell_id, str) or not cell_id:
                continue
            if expected is not None:
                expected_config = expected.get(cell_id)
                if expected_config is None:
                    continue
                expected_hash = config_hash(expected_config)
                if (
                    manifest.get("config_hash") != expected_hash
                    or config_hash(resolved) != expected_hash
                    or not _has_complete_artifacts(
                        manifest_path.parent,
                        expected_config,
                        status=str(manifest.get("status", "")),
                    )
                ):
                    continue
            elif manifest.get("status") != "complete":
                continue
            completed.add(cell_id)
        except (OSError, json.JSONDecodeError):
            continue
    return completed


def _has_complete_artifacts(
    run_root: Path, config: dict[str, Any], *, status: str
) -> bool:
    experiment = config.get("experiment", {})
    deferred = (
        isinstance(experiment, dict)
        and experiment.get("stage_evaluation") is False
    )
    if status not in ({"trained", "complete"} if deferred else {"complete"}):
        return False
    if status == "complete":
        required = (
            run_root / "metrics" / "task_score_matrix.csv",
            run_root / "metrics" / "summary.json",
        )
        if not all(path.is_file() for path in required):
            return False
    training_checksums: dict[str, str] | None = None
    if status == "trained":
        checksums_path = run_root / "checksums.json"
        if not checksums_path.is_file():
            return False
        payload = json.loads(checksums_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            return False
        training_checksums = payload
    tasks = config.get("benchmark", {}).get("tasks", [])
    max_tasks = experiment.get("max_tasks") if isinstance(experiment, dict) else None
    if max_tasks is not None:
        tasks = tasks[: int(max_tasks)]
    for index, task in enumerate(tasks):
        stage = run_root / "stages" / f"stage_{index + 1:02d}"
        if not (stage / "training_state.pt").is_file():
            return False
        try:
            payload = json.loads((stage / "stage.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        if payload.get("stage_index") != index or payload.get("task") != task.get(
            "name"
        ):
            return False
        if training_checksums is not None:
            checkpoint = stage / "training_state.pt"
            relative = checkpoint.relative_to(run_root).as_posix()
            if training_checksums.get(relative) != file_sha256(checkpoint):
                return False
    if status == "trained":
        return True
    variant = experiment.get("variant") if isinstance(experiment, dict) else None
    if variant in {
        "mechanism_trace_v1",
        "projected_ablation_v1",
        "sfor_family_trace_v1",
        "olora_component_trace_v1",
        "olora_component_ablation_v1",
    }:
        required_trace = (
            run_root / "stages" / "stage_01" / "mechanism_anchor.safetensors",
            run_root / "probes" / "task2_steps.parquet",
            run_root / "probes" / "layers.parquet",
            run_root / "probes" / "probe_manifest.json",
        )
        if not all(path.is_file() for path in required_trace):
            return False
    return not (
        variant in {"rank_ablation_v1", "qwen3_scaling_v1"}
        and not (run_root / "probes" / "steps.parquet").is_file()
    )


def build_command(
    cell: ExperimentCell,
    python_executable: str,
    output_root: Path | None = None,
) -> list[str]:
    original = cell.command().split()
    command = [python_executable, *original[1:]]
    if output_root is not None:
        command = _replace_override(
            command,
            "experiment.output_root",
            f"experiment.output_root={output_root.as_posix()}",
        )
    return command


def _replace_override(
    arguments: Iterable[str], key: str, replacement: str
) -> list[str]:
    prefix = f"{key}="
    replaced = False
    result: list[str] = []
    for argument in arguments:
        if argument.startswith(prefix):
            if not replaced:
                result.append(replacement)
                replaced = True
            continue
        result.append(argument)
    if not replaced:
        result.append(replacement)
    return result


def run_cells(
    cells: Iterable[ExperimentCell],
    *,
    python_executable: str,
    project_root: Path,
    runs_root: Path,
    logs_root: Path,
) -> tuple[str, ...]:
    cells = tuple(cells)
    completed = completed_cell_ids(
        runs_root,
        cells,
        output_root=runs_root,
    )
    logs_root.mkdir(parents=True, exist_ok=True)
    skipped: list[str] = []
    for cell in cells:
        if cell.cell_id in completed:
            print(f"SKIP complete {cell.cell_id}")
            skipped.append(cell.cell_id)
            continue
        command = build_command(cell, python_executable, output_root=runs_root)
        log_path = logs_root / f"{cell.cell_id}.log"
        print(f"RUN {cell.cell_id}: {' '.join(command)}")
        with log_path.open("a", encoding="utf-8") as stream:
            result = subprocess.run(
                command,
                cwd=project_root,
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=False,
            )
        if result.returncode != 0:
            raise RuntimeError(
                f"cell {cell.cell_id} failed with exit code {result.returncode}; "
                f"see {log_path}"
            )
    return tuple(skipped)
