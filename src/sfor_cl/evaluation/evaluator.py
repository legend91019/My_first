import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from sfor_cl.evaluation.sequence import sequence_summary


def write_predictions(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_score_matrix(path: Path, tasks: tuple[str, ...], matrix: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("stage", *tasks))
        for index, row in enumerate(matrix, start=1):
            writer.writerow(
                (index, *("" if np.isnan(value) else value for value in row))
            )
    summary = asdict(sequence_summary(matrix))
    path.with_name("summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def write_reference_scores(
    path: Path,
    tasks: tuple[str, ...],
    scores: np.ndarray,
    *,
    reference_type: str,
) -> None:
    values = np.asarray(scores, dtype=np.float64)
    if values.shape != (len(tasks),) or not np.isfinite(values).all():
        raise ValueError("reference scores must be a finite vector per task")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("task", "score"))
        writer.writerows(zip(tasks, values, strict=True))
    payload = {
        "reference_type": reference_type,
        "mean": float(np.mean(values)),
        "scores": {
            task: float(score) for task, score in zip(tasks, values, strict=True)
        },
    }
    path.with_suffix(".json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
