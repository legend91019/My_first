import csv
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from sfor_cl.models.factory import adaptation_mode
from sfor_cl.reporting.load import _config_axes, load_runs

MAIN_TABLE_METHODS = (
    "seq_lora",
    "inc_lora",
    "replay_5pct",
    "lwf",
    "ewc",
    "projected_lora",
    "olora",
    "n_lora",
    "sd_lora",
    "inflora",
    "cl_lora",
    "gorp",
    "sfor",
    "mature_sfor",
    "olora_bsr",
    "sd_lora_bsr",
)


def main_table_rows(rows: Sequence[dict[str, Any]]) -> tuple[dict[str, Any], ...]:
    order = {method: index for index, method in enumerate(MAIN_TABLE_METHODS)}
    rendered: list[dict[str, Any]] = []
    for row in rows:
        method = str(row["method"])
        if method not in order:
            raise ValueError(
                f"method {method!r} is not part of the approved main table"
            )
        provenance = row.get("provenance", {})
        if not provenance.get("label") or not provenance.get("commit"):
            raise ValueError(f"main-table provenance is incomplete for {method}")
        protocol = row.get("protocol", {})
        tasks = list(protocol.get("tasks", []))
        if not tasks:
            raise ValueError(f"main-table protocol audit is empty for {method}")
        costs = row.get("resource_costs", {})
        hardware = costs.get("hardware", {})
        evaluations = list(costs.get("evaluation", []))
        train_seconds = sum(float(task["wall_time_seconds"]) for task in tasks)
        evaluation_seconds = sum(
            float(stage["wall_time_seconds"]) for stage in evaluations
        )
        gpu_count = int(hardware.get("gpu_count", 0))
        method_resources = [task.get("method_resources", {}) for task in tasks]
        svd_seconds = sum(
            float(item.get("gorp_svd_seconds", 0.0))
            + float(item.get("feature_svd_seconds", 0.0))
            + float(item.get("inflora_svd_seconds", 0.0))
            for item in method_resources
        )
        svd_peak_matrix_elements = max(
            (
                max(
                    int(item.get("gorp_peak_matrix_elements", 0)),
                    int(item.get("feature_svd_peak_matrix_elements", 0)),
                )
                for item in method_resources
            ),
            default=0,
        )
        rendered.append(
            {
                **row,
                "method_label": provenance["label"],
                "adaptation": provenance.get("adaptation", "exact_or_protocol"),
                "adapted": provenance.get("adaptation") == "causal_lm_adaptation",
                "source_repository": provenance.get("repository", ""),
                "source_commit": provenance["commit"],
                "omissions": tuple(provenance.get("omissions", ())),
                "train_wall_time_seconds": train_seconds,
                "evaluation_wall_time_seconds": evaluation_seconds,
                "total_wall_time_seconds": train_seconds + evaluation_seconds,
                "gpu_hours": (train_seconds + evaluation_seconds)
                * gpu_count
                / 3600.0,
                "gpu_name": hardware.get("gpu_name", ""),
                "gpu_count": gpu_count,
                "gpu_total_bytes": int(hardware.get("gpu_total_bytes", 0)),
                "cuda_visible_devices": hardware.get("cuda_visible_devices", ""),
                "precision": hardware.get("precision", ""),
                "peak_allocated_bytes": max(
                    int(task.get("peak_allocated_bytes", 0)) for task in tasks
                ),
                "peak_reserved_bytes": max(
                    int(task.get("peak_reserved_bytes", 0)) for task in tasks
                ),
                "optimizer_steps": sum(
                    int(task.get("executed_steps", 0)) for task in tasks
                ),
                "training_examples": sum(
                    int(task.get("training_examples", 0)) for task in tasks
                ),
                "replay_replacements": sum(
                    int(task.get("replay_replacements", 0)) for task in tasks
                ),
                "fisher_examples": sum(
                    int(task.get("fisher_examples", 0)) for task in tasks
                ),
                "auxiliary_forwards": sum(
                    int(task.get("auxiliary_forwards", 0)) for task in tasks
                ),
                "svd_count": sum(int(task.get("svd_count", 0)) for task in tasks),
                "svd_seconds": svd_seconds,
                "svd_peak_matrix_elements": svd_peak_matrix_elements,
                "trainable_parameters_peak": max(
                    int(task.get("trainable_parameters", 0)) for task in tasks
                ),
                "stored_parameters_final": int(tasks[-1].get("stored_parameters", 0)),
                "gorp_full_rank_parameters": max(
                    (
                        int(item.get("gorp_full_rank_parameters", 0))
                        for item in method_resources
                    ),
                    default=0,
                ),
                "gorp_low_rank_parameters": max(
                    (
                        int(item.get("gorp_low_rank_parameters", 0))
                        for item in method_resources
                    ),
                    default=0,
                ),
                "gorp_svd_seconds": sum(
                    float(item.get("gorp_svd_seconds", 0.0))
                    for item in method_resources
                ),
                "gorp_peak_matrix_elements": max(
                    (
                        int(item.get("gorp_peak_matrix_elements", 0))
                        for item in method_resources
                    ),
                    default=0,
                ),
            }
        )
    return tuple(
        sorted(
            rendered,
            key=lambda row: (
                order[str(row["method"])],
                str(row.get("model", "")),
                str(row.get("order", "")),
                int(row.get("seed", 0)),
            ),
        )
    )


def _acquisition_scores(path: Path) -> dict[str, float]:
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"empty score matrix: {path}")
    tasks = tuple(name for name in rows[0] if name != "stage")
    if len(rows) != len(tasks):
        raise ValueError(f"score matrix must be square: {path}")
    diagonal: dict[str, float] = {}
    for index, task in enumerate(tasks):
        raw = rows[index].get(task, "")
        if raw == "":
            raise ValueError(f"missing acquisition score for {task}: {path}")
        diagonal[task] = float(raw)
    return diagonal


def load_revision_runs(root: Path) -> list[dict[str, Any]]:
    rows = load_runs(root)
    for row in rows:
        matrix = root / str(row["run_id"]) / "metrics" / "task_score_matrix.csv"
        row["acquisition_scores"] = _acquisition_scores(matrix)
    return rows


def load_reference_runs(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(root.glob("*/metrics/reference_scores.json")):
        run_root = path.parents[1]
        manifest = json.loads((run_root / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("status") != "complete":
            continue
        config = json.loads(
            (run_root / "resolved_config.yaml").read_text(encoding="utf-8")
        )
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows.append(
            {
                "run_id": run_root.name,
                **_config_axes(config),
                "reference_type": payload["reference_type"],
                "scores": payload["scores"],
            }
        )
    return rows


def _intransigence(
    acquisition: Mapping[str, Any] | Sequence[Any],
    reference: Mapping[str, Any] | Sequence[Any],
) -> float:
    if isinstance(acquisition, Mapping) and isinstance(reference, Mapping):
        if set(acquisition) != set(reference):
            raise ValueError("reference and acquisition tasks do not match")
        differences = [
            float(reference[task]) - float(acquisition[task]) for task in acquisition
        ]
    elif not isinstance(acquisition, Mapping) and not isinstance(reference, Mapping):
        if len(acquisition) != len(reference):
            raise ValueError("reference and acquisition lengths do not match")
        differences = [
            float(target) - float(observed)
            for observed, target in zip(acquisition, reference, strict=True)
        ]
    else:
        raise ValueError("reference and acquisition score formats do not match")
    if not differences or not np.isfinite(differences).all():
        raise ValueError("intransigence inputs must be finite and non-empty")
    return float(np.mean(differences))


def attach_intransigence(
    runs: list[dict[str, Any]], references: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    by_key = {
        (
            row["model"],
            row["benchmark"],
            row["seed"],
            row["reference_type"],
        ): row
        for row in references
    }
    results: list[dict[str, Any]] = []
    for row in runs:
        reference_type = (
            "single_task_full"
            if adaptation_mode(str(row["method"])) == "full"
            else "single_task_lora"
        )
        key = (row["model"], row["benchmark"], row["seed"], reference_type)
        if key not in by_key:
            raise ValueError(f"missing single-task reference for {key}")
        value = _intransigence(row["acquisition_scores"], by_key[key]["scores"])
        results.append(
            {**row, "intransigence": value, "negative_intransigence": -value}
        )
    return results


def load_stage_probe_rows(root: Path) -> list[dict[str, Any]]:
    try:
        import pandas as pd
    except ImportError as exc:
        raise RuntimeError(
            "pandas and PyArrow are required to load stage probes"
        ) from exc
    rows: list[dict[str, Any]] = []
    for path in sorted(root.glob("*/probes/stages.parquet")):
        frame = pd.read_parquet(path)
        if frame.empty:
            continue
        run_root = path.parents[1]
        config = json.loads(
            (run_root / "resolved_config.yaml").read_text(encoding="utf-8")
        )
        axes = _config_axes(config)
        rows.extend(
            {"run_id": run_root.name, **axes, **record}
            for record in frame.to_dict(orient="records")
        )
    return rows
