"""Post-run audit for a single frozen official-CL experiment cell."""

import csv
import json
import math
from pathlib import Path
from typing import Any


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _read_matrix(path: Path, task_names: tuple[str, ...]) -> list[list[float]]:
    task_count = len(task_names)
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.reader(stream))
    if len(rows) != task_count + 1 or len(rows[0]) != task_count + 1:
        raise ValueError("score matrix dimensions do not match configured tasks")
    if tuple(rows[0][1:]) != task_names:
        raise ValueError("score matrix header is malformed")
    matrix: list[list[float]] = []
    for row_index, row in enumerate(rows[1:]):
        if row[0] != str(row_index + 1):
            raise ValueError("score matrix stage numbers are not contiguous")
        values: list[float] = []
        for column, value in enumerate(row[1:]):
            if column > row_index:
                if value:
                    raise ValueError("future task score is present")
                values.append(float("nan"))
            else:
                parsed = float(value)
                if not math.isfinite(parsed):
                    raise ValueError("learned task score is not finite")
                if not 0.0 <= parsed <= 1.0:
                    raise ValueError("classification score is outside [0, 1]")
                values.append(parsed)
        matrix.append(values)
    return matrix


def _metrics(matrix: list[list[float]]) -> dict[str, float]:
    final = matrix[-1]
    diagonal = [matrix[index][index] for index in range(len(matrix))]
    aa = sum(final) / len(final)
    la = sum(diagonal) / len(diagonal)
    if len(matrix) == 1:
        bwt = fm = 0.0
    else:
        bwt = sum(
            final[index] - diagonal[index] for index in range(len(matrix) - 1)
        ) / (len(matrix) - 1)
        forgetting = [
            max(matrix[row][index] for row in range(index, len(matrix) - 1))
            - final[index]
            for index in range(len(matrix) - 1)
        ]
        fm = sum(forgetting) / len(forgetting)
    return {"aa": aa, "la": la, "bwt": bwt, "fm": fm}


def _assert_close(name: str, actual: float, expected: Any) -> None:
    if not isinstance(expected, (int, float)) or not math.isclose(
        actual, float(expected), rel_tol=1e-7, abs_tol=1e-7
    ):
        raise ValueError(f"summary {name} disagrees with score matrix")


def _prediction_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"prediction row is not an object: {path}")
            rows.append(value)
    return rows


def audit_faithful_cell(run_root: Path) -> dict[str, Any]:
    manifest = _read_json(run_root / "manifest.json")
    if manifest.get("status") != "complete":
        raise ValueError("cell is not complete")
    config = _read_json(run_root / "resolved_config.yaml")
    benchmark = config.get("benchmark", {})
    benchmark_name = benchmark.get("name")
    if benchmark_name not in {
        "official_cl_benchmark_v2",
        "official_cl_benchmark_v3",
    }:
        raise ValueError("cell is not in the official benchmark namespace")
    contract = manifest.get("protocol_contract", {})
    experiment = config.get("experiment", {})
    for key in ("protocol_hash", "asset_manifest_hash"):
        if contract.get(key) != experiment.get(key):
            raise ValueError(f"protocol contract mismatch for {key}")
    expected_decoding = (
        "manifest_option_constrained_greedy"
        if benchmark_name == "official_cl_benchmark_v2"
        else "free_greedy"
    )
    if contract.get("evaluation_decoding") != expected_decoding:
        raise ValueError(f"cell does not use required decoding={expected_decoding}")
    tasks = benchmark.get("tasks", [])
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("cell has no configured tasks")
    task_names = tuple(task["name"] for task in tasks)
    matrix = _read_matrix(
        run_root / "metrics" / "task_score_matrix.csv", task_names
    )
    metrics = _metrics(matrix)
    summary = _read_json(run_root / "metrics" / "summary.json")
    for name, value in metrics.items():
        summary_name = "immediate_acquisition" if name == "la" else name
        _assert_close(name, value, summary.get(summary_name))

    illegal = 0
    prediction_rows = 0
    for stage in range(1, len(task_names) + 1):
        for task_index in range(stage):
            task = tasks[task_index]
            path = run_root / "predictions" / f"stage_{stage:02d}_{task['name']}.jsonl"
            rows = _prediction_rows(path)
            if len(rows) != int(task["test_samples"]):
                raise ValueError(f"prediction row count mismatch for {path}")
            labels = {str(label).casefold() for label in task.get("labels", ())}
            for row in rows:
                reference = str(row.get("reference", "")).casefold()
                prediction = row.get("prediction")
                if reference not in labels:
                    raise ValueError(f"reference is outside official labels: {path}")
                if prediction is not None and str(prediction).casefold() not in labels:
                    raise ValueError(f"prediction is outside official labels: {path}")
                row_illegal = bool(row.get("illegal_label"))
                row_illegal = row_illegal or prediction is None
                illegal += row_illegal
                if row_illegal != bool(row.get("illegal_label")):
                    raise ValueError(f"prediction illegal flag mismatch: {path}")
                prediction_rows += 1
    if illegal and benchmark_name == "official_cl_benchmark_v2":
        raise ValueError(f"illegal label count is {illegal}")

    protocol = manifest.get("protocol", {})
    audits = protocol.get("tasks", [])
    if protocol.get("method") is None or len(audits) != len(task_names):
        raise ValueError("protocol audit does not cover every task")
    resources = {
        "optimizer_steps": 0,
        "training_examples": 0,
        "auxiliary_forwards": 0,
        "peak_allocated_bytes": 0,
        "peak_reserved_bytes": 0,
        "wall_time_seconds": 0.0,
    }
    for audit in audits:
        if audit.get("planned_steps") != audit.get("executed_steps"):
            raise ValueError("optimizer steps do not match the plan")
        if not audit.get("history_unchanged", False):
            raise ValueError("historical parameters changed")
        for key in (
            "executed_steps",
            "training_examples",
            "auxiliary_forwards",
        ):
            resources[key if key != "executed_steps" else "optimizer_steps"] += int(
                audit[key]
            )
        for key in ("peak_allocated_bytes", "peak_reserved_bytes"):
            resources[key] = max(resources[key], int(audit[key]))
        resources["wall_time_seconds"] += float(audit["wall_time_seconds"])
        for value in audit.get("loss_components", {}).values():
            if not math.isfinite(float(value)):
                raise ValueError("non-finite training loss")
    return {
        "run_root": str(run_root),
        "method": protocol["method"],
        "tasks": list(task_names),
        "metrics": metrics,
        "illegal_labels": illegal,
        "prediction_rows": prediction_rows,
        "resources": resources,
        "matrix": matrix,
    }
