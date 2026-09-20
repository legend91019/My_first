import csv
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from sfor_cl.models.factory import adaptation_mode
from sfor_cl.reporting.aggregate import AggregationError, aggregate_three_seeds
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
    "gorp",
    "sfor",
    "mature_sfor",
    "olora_bsr",
    "sd_lora_bsr",
)
MAIN_TABLE_MODELS = ("qwen3_4b_base", "qwen3_8b_base")
MAIN_ORDERS = ("order_1", "order_2", "order_3")
MAIN_SEEDS = (42, 2026, 38)
MAIN_METRICS = ("aa", "la", "bwt", "fm", "invalid_count", "invalid_rate")
_TASK_RESOURCE_FIELDS = frozenset(
    {
        "wall_time_seconds",
        "peak_allocated_bytes",
        "peak_reserved_bytes",
        "planned_steps",
        "executed_steps",
        "trainable_parameters",
        "stored_parameters",
        "training_examples",
        "replay_replacements",
        "fisher_examples",
        "auxiliary_forwards",
        "svd_count",
        "method_resources",
    }
)
_HARDWARE_FIELDS = frozenset(
    {
        "gpu_name",
        "gpu_count",
        "gpu_total_bytes",
        "cuda_visible_devices",
        "precision",
    }
)


def aggregate_main_group(
    rows: Sequence[dict[str, Any]],
) -> tuple[dict[str, Any], ...]:
    cells = tuple(rows)
    if not cells:
        raise ValueError("main-group aggregation requires complete cells")
    for row in cells:
        _validate_main_cell(row)
    identities = {_main_identity(row) for row in cells}
    if len(identities) != 1:
        raise ValueError(
            "main-group cells do not share one run identity/protocol contract"
        )
    identity = next(iter(identities))
    keys = [
        (row["model"], row["method"], row["order"], int(row["seed"])) for row in cells
    ]
    if len(set(keys)) != len(keys):
        raise ValueError("main-group cells contain a duplicate axis tuple")

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in cells:
        key = (str(row["model"]), str(row["method"]))
        grouped.setdefault(key, []).append(row)
    if len(grouped) != 1:
        raise ValueError("main-group aggregation requires one model and method")
    results: list[dict[str, Any]] = []
    for (model, method), group in sorted(
        grouped.items(),
        key=lambda item: (
            item[0][0],
            MAIN_TABLE_METHODS.index(item[0][1]),
        ),
    ):
        orders: dict[str, Any] = {}
        for order in MAIN_ORDERS:
            order_rows = [row for row in group if row["order"] == order]
            if len(order_rows) != 3:
                raise ValueError(
                    f"main-table seed grid is incomplete for {model}/{method}/{order}"
                )
            summary: dict[str, Any] = {"n": 3, "seeds": MAIN_SEEDS}
            for metric in MAIN_METRICS:
                try:
                    aggregate = aggregate_three_seeds(
                        order_rows,
                        group_by=("model", "method", "order"),
                        value=metric,
                    )[0]
                except AggregationError as exc:
                    raise ValueError(
                        "main-table seed aggregation failed for "
                        f"{model}/{method}/{order}"
                    ) from exc
                summary[metric] = {
                    "mean": aggregate[f"{metric}_mean"],
                    "std": aggregate[f"{metric}_std"],
                }
            orders[order] = summary
        if len(group) != 9 or {str(row["order"]) for row in group} != set(MAIN_ORDERS):
            raise ValueError(
                f"main-table order grid is incomplete for {model}/{method}"
            )
        results.append(
            {
                "model": model,
                "method": method,
                "benchmark": identity[0],
                "protocol_hash": identity[1],
                "asset_manifest_hash": identity[2],
                "selection_lock_hash": identity[3],
                "deployment_commit": identity[4],
                "deployment_tree": identity[5],
                "deployment_archive_sha256": identity[6],
                "orders": orders,
                "avg": {
                    metric: float(
                        np.mean(
                            [orders[order][metric]["mean"] for order in MAIN_ORDERS]
                        )
                    )
                    for metric in MAIN_METRICS
                },
                "cells": main_table_rows(group),
            }
        )
    return tuple(results)


def aggregate_main_table(
    rows: Sequence[dict[str, Any]],
) -> tuple[dict[str, Any], ...]:
    cells = tuple(rows)
    expected_axes = {
        (model, method, order, seed)
        for model in MAIN_TABLE_MODELS
        for method in MAIN_TABLE_METHODS
        for order in MAIN_ORDERS
        for seed in MAIN_SEEDS
    }
    actual_axes = {
        (
            str(row.get("model", "")),
            str(row.get("method", "")),
            str(row.get("order", "")),
            int(row.get("seed", -1)),
        )
        for row in cells
    }
    if len(cells) != 270 or len(actual_axes) != 270 or actual_axes != expected_axes:
        raise ValueError("complete main-table aggregation requires exactly 270 cells")
    identities = {_main_identity(row) for row in cells}
    if len(identities) != 1:
        raise ValueError("main-table cells do not share one run identity")
    results: list[dict[str, Any]] = []
    for model in MAIN_TABLE_MODELS:
        for method in MAIN_TABLE_METHODS:
            group = [
                row
                for row in cells
                if row["model"] == model and row["method"] == method
            ]
            results.extend(aggregate_main_group(group))
    return tuple(results)


def _main_identity(row: dict[str, Any]) -> tuple[str, ...]:
    return (
        str(row.get("benchmark", "")),
        str(row.get("protocol_hash", "")),
        str(row.get("asset_manifest_hash", "")),
        str(row.get("selection_lock_hash", "")),
        str(row.get("deployment_commit", "")),
        str(row.get("deployment_tree", "")),
        str(row.get("deployment_archive_sha256", "")),
    )


def _validate_main_cell(row: dict[str, Any]) -> None:
    method = str(row.get("method", ""))
    if method not in MAIN_TABLE_METHODS:
        raise ValueError(f"main-table method is not approved: {method!r}")
    if row.get("status", "complete") != "complete":
        raise ValueError(f"main-table cell is incomplete for {method}")
    if row.get("experiment") != "revision/main":
        raise ValueError("main-table cell is not from experiment=revision/main")
    if row.get("variant") != "main_outcomes":
        raise ValueError("main-table cell is not variant=main_outcomes")
    if row.get("benchmark") != "official_cl_benchmark_v3":
        raise ValueError("main-table cell is not faithful v3")
    if row.get("protocol_hash") != "official_cl_benchmark_v3" or not _is_sha256(
        row.get("asset_manifest_hash")
    ):
        raise ValueError("main-table cell protocol contract is invalid")
    if not _is_sha256(row.get("selection_lock_hash")):
        raise ValueError("main-table selection lock identity is invalid")
    for key in ("deployment_commit", "deployment_tree"):
        if not _is_hex_digest(row.get(key), 40):
            raise ValueError("main-table deployment identity is invalid")
    if not _is_sha256(row.get("deployment_archive_sha256")):
        raise ValueError("main-table deployment identity is invalid")
    for metric in MAIN_METRICS:
        try:
            value = float(row[metric])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"main-table metric {metric} is missing") from exc
        if not np.isfinite(value):
            raise ValueError(f"main-table metric {metric} must be finite")
        if metric.startswith("invalid_") and value < 0:
            raise ValueError(f"main-table metric {metric} cannot be negative")
    matrix = np.asarray(row.get("task_score_matrix"), dtype=np.float64)
    if matrix.shape != (4, 4):
        raise ValueError("main-table task matrix must be 4 by 4")
    if (
        not np.isfinite(matrix[np.tril_indices(4)]).all()
        or np.isfinite(matrix[np.triu_indices(4, 1)]).any()
    ):
        raise ValueError("main-table task matrix is incomplete or noncausal")
    protocol = row.get("protocol")
    tasks = protocol.get("tasks") if isinstance(protocol, Mapping) else None
    if not isinstance(tasks, list) or len(tasks) != 4:
        raise ValueError("main-table resource task evidence is incomplete")
    for task in tasks:
        if not isinstance(task, Mapping) or not _TASK_RESOURCE_FIELDS.issubset(task):
            raise ValueError("main-table resource task fields are incomplete")
        if not isinstance(task["method_resources"], Mapping):
            raise ValueError("main-table method resource evidence is invalid")
    costs = row.get("resource_costs")
    if not isinstance(costs, Mapping):
        raise ValueError("main-table resource costs are missing")
    hardware = costs.get("hardware")
    evaluations = costs.get("evaluation")
    if not isinstance(hardware, Mapping) or not _HARDWARE_FIELDS.issubset(hardware):
        raise ValueError("main-table hardware resource evidence is incomplete")
    if (
        not isinstance(evaluations, list)
        or not evaluations
        or any(
            not isinstance(item, Mapping) or "wall_time_seconds" not in item
            for item in evaluations
        )
    ):
        raise ValueError("main-table evaluation resource evidence is incomplete")


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value.lower())
    )


def _is_hex_digest(value: Any, length: int) -> bool:
    return (
        isinstance(value, str)
        and len(value) == length
        and all(character in "0123456789abcdef" for character in value.lower())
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
                "gpu_hours": (train_seconds + evaluation_seconds) * gpu_count / 3600.0,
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
    tasks, matrix = _score_matrix(path)
    scores: dict[str, float] = {}
    for index, task in enumerate(tasks):
        value = matrix[index][index]
        if value is None:
            raise ValueError(f"missing acquisition score for {task} in {path}")
        scores[task] = value
    return scores


def _score_matrix(path: Path) -> tuple[tuple[str, ...], list[list[float | None]]]:
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"empty score matrix: {path}")
    tasks = tuple(name for name in rows[0] if name != "stage")
    if len(rows) != len(tasks):
        raise ValueError(f"score matrix must be square: {path}")
    matrix: list[list[float | None]] = []
    for row_index, row in enumerate(rows):
        if int(row.get("stage", 0)) != row_index + 1:
            raise ValueError(f"score matrix stages are not sequential: {path}")
        values: list[float | None] = []
        for task in tasks:
            raw = row.get(task, "")
            values.append(None if raw == "" else float(raw))
        matrix.append(values)
    numeric = np.asarray(matrix, dtype=np.float64)
    if (
        not np.isfinite(numeric[np.tril_indices(len(tasks))]).all()
        or np.isfinite(numeric[np.triu_indices(len(tasks), 1)]).any()
    ):
        raise ValueError(f"score matrix has invalid learned/future entries: {path}")
    return tasks, matrix


def _invalid_output_totals(manifest: dict[str, Any]) -> tuple[int, float]:
    audit = manifest.get("label_audit", {})
    if not isinstance(audit, dict):
        raise ValueError("label audit must be a mapping")
    failures = 0
    rows = 0
    for stage in audit.values():
        if not isinstance(stage, dict):
            raise ValueError("label audit stage must be a mapping")
        for task in stage.values():
            if not isinstance(task, dict):
                raise ValueError("label audit task must be a mapping")
            failures += int(task["failures"])
            rows += int(task["rows"])
    if failures < 0 or rows < failures:
        raise ValueError("label audit counts are invalid")
    return failures, failures / rows if rows else 0.0


def load_revision_runs(root: Path) -> list[dict[str, Any]]:
    rows = load_runs(root)
    for row in rows:
        matrix = root / str(row["run_id"]) / "metrics" / "task_score_matrix.csv"
        manifest = json.loads(
            (root / str(row["run_id"]) / "manifest.json").read_text(encoding="utf-8")
        )
        _, values = _score_matrix(matrix)
        row["acquisition_scores"] = _acquisition_scores(matrix)
        row["task_score_matrix"] = values
        row["la"] = float(row.get("la", row["immediate_acquisition"]))
        row["invalid_count"], row["invalid_rate"] = _invalid_output_totals(manifest)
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
