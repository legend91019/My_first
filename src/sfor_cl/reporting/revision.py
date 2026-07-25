import csv
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from sfor_cl.models.factory import adaptation_mode
from sfor_cl.reporting.load import _config_axes, load_runs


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
