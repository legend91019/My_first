from __future__ import annotations

import math

import pytest

from sfor_cl.reporting.olora_hard import aggregate_olora_hard_protection
from sfor_cl.runtime.revision_experiments import expand_olora_hard_protection_v1

SEED_OFFSET = {38: -0.1, 42: 0.0, 2026: 0.1}


def _rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for cell in expand_olora_hard_protection_v1():
        tasks = tuple(f"{cell.order}_task_{index}" for index in range(1, 5))
        offset = SEED_OFFSET[cell.seed]
        matrix = [
            [
                None if column > stage else 0.5 + offset + stage * 0.01 + column * 0.001
                for column in range(4)
            ]
            for stage in range(4)
        ]
        rows.append(
            {
                "cell_id": cell.cell_id,
                "method": cell.method,
                "order": cell.order,
                "seed": cell.seed,
                "status": "complete",
                "variant": cell.variant,
                "aa": 0.6 + offset,
                "la": 0.7 + offset,
                "bwt": -0.2 + offset,
                "fm": 0.2 + offset,
                "acquisition_scores": dict.fromkeys(tasks, 0.7 + offset),
                "task_score_matrix": matrix,
            }
        )
    return rows


def test_aggregate_olora_hard_reports_three_seed_metrics_and_matrices() -> None:
    report = aggregate_olora_hard_protection(_rows())

    assert report["schema_version"] == 1
    assert report["recipe"] == "olora_hard_protection_v1"
    assert report["cell_count"] == 12
    assert len(report["groups"]) == 4
    group = next(
        item
        for item in report["groups"]
        if item["method"] == "olora_hard_only" and item["order"] == "order_2"
    )
    assert group["seeds"] == [38, 42, 2026]
    assert group["metrics"]["aa"] == pytest.approx({"mean": 0.6, "std": 0.1})
    assert group["metrics"]["la"] == pytest.approx({"mean": 0.7, "std": 0.1})
    assert group["metrics"]["immediate_acquisition"] == group["metrics"]["la"]
    assert group["task_score_matrix"]["mean"][0][0] == pytest.approx(0.5)
    assert group["task_score_matrix"]["std"][0][0] == pytest.approx(0.1)
    assert group["task_score_matrix"]["mean"][0][1] is None
    first_task = group["tasks"][0]
    assert group["final_task_accuracy"][first_task] == pytest.approx(
        {"mean": 0.53, "std": 0.1}
    )


def test_aggregate_olora_hard_rejects_an_incomplete_seed_grid() -> None:
    rows = _rows()

    with pytest.raises(ValueError, match="exactly 12 cells"):
        aggregate_olora_hard_protection(rows[:-1])


def test_aggregate_olora_hard_rejects_task_order_mismatch() -> None:
    rows = _rows()
    target = next(
        row
        for row in rows
        if row["method"] == "olora_hard_only"
        and row["order"] == "order_2"
        and row["seed"] == 42
    )
    scores = target["acquisition_scores"]
    assert isinstance(scores, dict)
    target["acquisition_scores"] = dict(reversed(tuple(scores.items())))

    with pytest.raises(ValueError, match="task order"):
        aggregate_olora_hard_protection(rows)


def test_aggregate_olora_hard_rejects_nonfinite_metrics() -> None:
    rows = _rows()
    rows[0]["aa"] = math.nan

    with pytest.raises(ValueError, match="finite aa"):
        aggregate_olora_hard_protection(rows)
