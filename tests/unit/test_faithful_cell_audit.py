import csv
import json
from pathlib import Path

import pytest

from sfor_cl.reporting.faithful_cell import audit_faithful_cell


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _cell(
    tmp_path: Path,
    *,
    illegal: bool = False,
    benchmark: str = "official_cl_benchmark_v2",
) -> Path:
    tasks = [
        {"name": "first", "test_samples": 1, "labels": ["yes", "no"]},
        {"name": "second", "test_samples": 1, "labels": ["up", "down"]},
    ]
    _write_json(
        tmp_path / "resolved_config.yaml",
        {
            "benchmark": {
                "name": benchmark,
                "tasks": tasks,
            },
            "experiment": {
                "protocol_hash": benchmark,
                "asset_manifest_hash": "asset",
            },
        },
    )
    protocol_tasks = [
        {
            "task_name": task["name"],
            "planned_steps": 2,
            "executed_steps": 2,
            "wall_time_seconds": 3.0,
            "peak_allocated_bytes": 10,
            "peak_reserved_bytes": 12,
            "training_examples": 8,
            "auxiliary_forwards": 0,
            "stored_parameters": 4,
            "history_unchanged": True,
            "loss_components": {"ce": 1.0},
        }
        for task in tasks
    ]
    _write_json(
        tmp_path / "manifest.json",
        {
            "status": "complete",
            "protocol_contract": {
                "protocol_hash": benchmark,
                "asset_manifest_hash": "asset",
                "evaluation_decoding": (
                    "manifest_option_constrained_greedy"
                    if benchmark == "official_cl_benchmark_v2"
                    else "free_greedy"
                ),
            },
            "protocol": {"method": "seq_lora", "tasks": protocol_tasks},
        },
    )
    matrix_path = tmp_path / "metrics" / "task_score_matrix.csv"
    matrix_path.parent.mkdir()
    with matrix_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerows(
            (("stage", "first", "second"), (1, 0.8, ""), (2, 0.6, 1.0))
        )
    _write_json(
        tmp_path / "metrics" / "summary.json",
        {"aa": 0.8, "bwt": -0.2, "fm": 0.2, "immediate_acquisition": 0.9},
    )
    for stage, names in ((1, ("first",)), (2, ("first", "second"))):
        for name in names:
            label = "yes" if name == "first" else "up"
            prediction = None if illegal and stage == 2 and name == "first" else label
            _write_json(
                tmp_path / "predictions" / f"stage_{stage:02d}_{name}.jsonl",
                {
                    "prediction": prediction,
                    "raw_prediction": "unknown" if prediction is None else label,
                    "reference": label,
                    "illegal_label": prediction is None,
                },
            )
    return tmp_path


def test_faithful_cell_audit_recomputes_metrics_and_resources(tmp_path: Path) -> None:
    result = audit_faithful_cell(_cell(tmp_path))

    assert result["metrics"] == pytest.approx(
        {"aa": 0.8, "la": 0.9, "bwt": -0.2, "fm": 0.2}
    )
    assert result["illegal_labels"] == 0
    assert result["resources"]["optimizer_steps"] == 4
    assert result["resources"]["training_examples"] == 16
    assert result["resources"]["peak_allocated_bytes"] == 10
    assert result["resources"]["peak_reserved_bytes"] == 12


def test_faithful_cell_audit_rejects_illegal_labels(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="illegal label"):
        audit_faithful_cell(_cell(tmp_path, illegal=True))


def test_v3_faithful_cell_audit_reports_illegal_labels_without_hiding_them(
    tmp_path: Path,
) -> None:
    result = audit_faithful_cell(
        _cell(
            tmp_path,
            illegal=True,
            benchmark="official_cl_benchmark_v3",
        )
    )

    assert result["illegal_labels"] == 1
    assert result["prediction_rows"] == 3
