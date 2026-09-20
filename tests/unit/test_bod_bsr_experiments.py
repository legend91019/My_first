import copy
from dataclasses import replace

import pytest

from sfor_cl.config.presets import compose_paper_config
from sfor_cl.runtime.bod_bsr_experiments import (
    BOD_VALIDATION_GRIDS,
    BodCandidateRecord,
    build_bod_selection_lock,
    expand_bod_extension_cells,
    expand_bod_gate_cells,
    expand_bod_validation_cells,
    validate_bod_selection_lock,
)


def _compose(cell):
    return compose_paper_config(cell.command().split()[4:])


def _records() -> list[BodCandidateRecord]:
    deployment = {
        "commit_sha": "1" * 40,
        "tree_sha": "2" * 40,
        "archive_sha256": "3" * 64,
    }
    return [
        BodCandidateRecord(
            method=method,
            candidate_id=str(index),
            score=0.8 + index / 100,
            split_hash="4" * 64,
            source_config_hash=str(index + 5) * 64,
            source_run_id=f"{method}-{index}",
            deployment_identity=deployment,
        )
        for method in BOD_VALIDATION_GRIDS
        for index in range(4)
    ]


def test_bod_validation_has_equal_predeclared_four_candidate_budget() -> None:
    expected = (
        {"bsr_effective_weight": 0.01},
        {"bsr_effective_weight": 0.1},
        {"bsr_effective_weight": 1.0},
        {"bsr_effective_weight": 10.0},
    )
    assert BOD_VALIDATION_GRIDS["bod_projected_lora"] == expected
    assert BOD_VALIDATION_GRIDS["bod_olora"] == expected
    cells = expand_bod_validation_cells()
    assert len(cells) == 8
    assert all(cell.variant == "validation_only" for cell in cells)


def test_bod_gate_uses_v3_full_free_generation_protocol() -> None:
    cells = expand_bod_gate_cells(
        {"bod_projected_lora": 0.1, "bod_olora": 1.0}
    )

    assert len(cells) == 2
    for cell in cells:
        config = _compose(cell)
        assert config.benchmark.name == "official_cl_benchmark_v3"
        assert config.model.alias == "qwen3_4b_base"
        assert config.benchmark.order == "order_1"
        assert config.seed == 42
        assert config.evaluation.decoding == "free_greedy"
        assert all(task.test_samples == 7_600 for task in config.benchmark.tasks)


def test_bod_extension_is_exactly_36_cells() -> None:
    cells = expand_bod_extension_cells(
        {"bod_projected_lora": 0.1, "bod_olora": 1.0},
        allow_full_grid=True,
    )

    assert len(cells) == 36
    assert {cell.method for cell in cells} == {
        "bod_projected_lora",
        "bod_olora",
    }
    assert {cell.model for cell in cells} == {"qwen3_4b_base", "qwen3_8b_base"}
    assert {cell.order for cell in cells} == {"order_1", "order_2", "order_3"}
    assert {cell.seed for cell in cells} == {42, 2026, 38}


def test_bod_extension_requires_explicit_full_grid_confirmation() -> None:
    with pytest.raises(PermissionError, match="explicit confirmation"):
        expand_bod_extension_cells(
            {"bod_projected_lora": 0.1, "bod_olora": 1.0},
            allow_full_grid=False,
        )


def test_bod_lock_binds_complete_evidence_and_deployment() -> None:
    lock = build_bod_selection_lock(
        _records(),
        protocol_hash="official_cl_benchmark_v3",
        asset_manifest_hash="9" * 64,
    )

    validate_bod_selection_lock(lock)
    assert lock["methods"]["bod_olora"]["candidate_id"] == "3"
    tampered = copy.deepcopy(lock)
    tampered["methods"]["bod_olora"]["candidates"][0]["score"] += 0.01
    with pytest.raises(ValueError, match="lock hash"):
        validate_bod_selection_lock(tampered)


def test_bod_lock_rejects_mixed_deployments() -> None:
    records = _records()
    records[0] = replace(
        records[0],
        deployment_identity={
            "commit_sha": "a" * 40,
            "tree_sha": "b" * 40,
            "archive_sha256": "c" * 64,
        },
    )

    with pytest.raises(ValueError, match="deployment"):
        build_bod_selection_lock(
            records,
            protocol_hash="official_cl_benchmark_v3",
            asset_manifest_hash="9" * 64,
        )
