from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from typing import Any

from sfor_cl.runtime.revision_experiments import expand_olora_hard_protection_v1

_METRICS = ("aa", "la", "bwt", "fm")
_SEEDS = (38, 42, 2026)


def _mean_std(values: Sequence[float]) -> dict[str, float]:
    return {
        "mean": statistics.mean(values),
        "std": statistics.stdev(values),
    }


def _learned_score(value: float | None) -> float:
    if value is None:
        raise ValueError("learned-task matrix entry is missing")
    return value


def _validated_matrix(
    row: dict[str, Any], tasks: tuple[str, ...]
) -> list[list[float | None]]:
    raw = row.get("task_score_matrix")
    if not isinstance(raw, list) or len(raw) != len(tasks):
        raise ValueError("task score matrix dimensions differ from the task order")
    matrix: list[list[float | None]] = []
    for stage, raw_row in enumerate(raw):
        if not isinstance(raw_row, list) or len(raw_row) != len(tasks):
            raise ValueError("task score matrix dimensions differ from the task order")
        values: list[float | None] = []
        for task_index, value in enumerate(raw_row):
            if task_index > stage:
                if value is not None:
                    raise ValueError("future-task matrix entries must be null")
                values.append(None)
                continue
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError("learned-task matrix entries must be finite")
            parsed = float(value)
            if not 0.0 <= parsed <= 1.0:
                raise ValueError("task accuracy must be within [0, 1]")
            values.append(parsed)
        matrix.append(values)
    return matrix


def aggregate_olora_hard_protection(
    rows: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    expected_cells = expand_olora_hard_protection_v1()
    expected_axes = {
        (cell.cell_id, cell.method, cell.order, cell.seed, cell.variant)
        for cell in expected_cells
    }
    actual_axes = {
        (
            row.get("cell_id"),
            row.get("method"),
            row.get("order"),
            row.get("seed"),
            row.get("variant"),
        )
        for row in rows
    }
    if len(rows) != 12 or len(actual_axes) != 12 or actual_axes != expected_axes:
        raise ValueError("O-LoRA hard-protection summary requires exactly 12 cells")

    by_axis = {
        (str(row["method"]), str(row["order"]), int(row["seed"])): row for row in rows
    }
    group_axes = tuple(
        dict.fromkeys((cell.method, cell.order) for cell in expected_cells)
    )
    groups: list[dict[str, Any]] = []
    for method, order in group_axes:
        group = [by_axis[(method, order, seed)] for seed in _SEEDS]
        tasks_by_seed: list[tuple[str, ...]] = []
        matrices: list[list[list[float | None]]] = []
        for row in group:
            if row.get("status") != "complete":
                raise ValueError(f"incomplete cell in {method}/{order}")
            acquisition = row.get("acquisition_scores")
            if not isinstance(acquisition, dict) or not acquisition:
                raise ValueError("cell acquisition scores do not define a task order")
            tasks = tuple(str(task) for task in acquisition)
            tasks_by_seed.append(tasks)
            matrices.append(_validated_matrix(row, tasks))
            for metric in _METRICS:
                value = row.get(metric)
                if not isinstance(value, (int, float)) or not math.isfinite(
                    float(value)
                ):
                    raise ValueError(f"cell must contain finite {metric}")
        if len(set(tasks_by_seed)) != 1:
            raise ValueError(f"task order differs across seeds for {method}/{order}")
        tasks = tasks_by_seed[0]

        metrics = {
            metric: _mean_std([float(row[metric]) for row in group])
            for metric in _METRICS
        }
        metrics["immediate_acquisition"] = dict(metrics["la"])
        matrix_mean: list[list[float | None]] = []
        matrix_std: list[list[float | None]] = []
        for stage in range(len(tasks)):
            mean_row: list[float | None] = []
            std_row: list[float | None] = []
            for task_index in range(len(tasks)):
                if task_index > stage:
                    mean_row.append(None)
                    std_row.append(None)
                    continue
                values = [
                    _learned_score(matrix[stage][task_index]) for matrix in matrices
                ]
                mean_std = _mean_std(values)
                mean_row.append(mean_std["mean"])
                std_row.append(mean_std["std"])
            matrix_mean.append(mean_row)
            matrix_std.append(std_row)

        groups.append(
            {
                "method": method,
                "order": order,
                "seeds": list(_SEEDS),
                "tasks": list(tasks),
                "metrics": metrics,
                "final_task_accuracy": {
                    task: _mean_std(
                        [_learned_score(matrix[-1][index]) for matrix in matrices]
                    )
                    for index, task in enumerate(tasks)
                },
                "task_score_matrix": {
                    "mean": matrix_mean,
                    "std": matrix_std,
                },
            }
        )

    return {
        "schema_version": 1,
        "recipe": "olora_hard_protection_v1",
        "cell_count": 12,
        "groups": groups,
    }
