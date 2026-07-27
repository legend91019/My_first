import json
from pathlib import Path

import pytest

from sfor_cl.methods.provenance import MAIN_PROVENANCE
from sfor_cl.runtime.manifest import RunStore, config_hash
from sfor_cl.runtime.validation_selection import (
    VALIDATION_GRIDS,
    CandidateResult,
    fixed_official_selection,
    select_validation_candidate,
    validation_indices,
)
from sfor_cl.training.audit import ProtocolAudit, TaskAudit


def _task(**overrides: object) -> TaskAudit:
    values: dict[str, object] = {
        "task_name": "task_a",
        "task_index": 1,
        "planned_steps": 250,
        "executed_steps": 250,
        "configured_lr": 1e-4,
        "initial_lr": 1e-4,
        "final_lr": 0.0,
        "wall_time_seconds": 12.5,
        "peak_allocated_bytes": 1024,
        "peak_reserved_bytes": 2048,
        "trainable_parameters": 100,
        "stored_parameters": 200,
        "training_examples": 2000,
        "replay_replacements": 0,
        "fisher_examples": 0,
        "auxiliary_forwards": 0,
        "svd_count": 0,
        "method_resources": {},
        "loss_components": {"ce": 1.0},
        "history_unchanged": True,
        "wrp_post_violation": 0.0,
    }
    values.update(overrides)
    return TaskAudit(**values)


def test_main_provenance_is_complete_and_marks_adaptations() -> None:
    assert len(MAIN_PROVENANCE) == 14
    for name in ("sd_lora", "inflora", "cl_lora"):
        assert MAIN_PROVENANCE[name].adaptation == "causal_lm_adaptation"
    assert MAIN_PROVENANCE["cl_lora"].omissions == (
        "class_prototype_head",
        "concatenated_visual_feature_classifier",
        "classifier_weight_similarity_reconstruction",
    )


@pytest.mark.parametrize(
    ("method", "task", "message"),
    [
        ("seq_lora", _task(executed_steps=249), "optimizer steps"),
        ("seq_lora", _task(initial_lr=2e-4), "initial learning rate"),
        ("replay_5pct", _task(replay_replacements=99), "Replay-5%"),
        ("ewc", _task(fisher_examples=99), "Fisher"),
        ("seq_lora", _task(wall_time_seconds=0.0), "wall time"),
        ("seq_lora", _task(peak_allocated_bytes=-1), "memory"),
        (
            "gorp",
            _task(method_resources={"gorp_svd_seconds": -1.0}),
            "method resource",
        ),
    ],
)
def test_protocol_audit_rejects_budget_and_resource_mismatches(
    method: str, task: TaskAudit, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        ProtocolAudit(method).finish_task(task)


def test_validation_selection_rejects_test_records_and_wrong_budget() -> None:
    with pytest.raises(ValueError, match="validation"):
        select_validation_candidate(
            [CandidateResult("a", "test", "split", 0.9, "hash")]
        )
    records = [
        CandidateResult(str(index), "validation", "split", float(index), "hash")
        for index in range(3)
    ]
    with pytest.raises(ValueError, match="four candidates"):
        select_validation_candidate(records)


def test_validation_selection_is_deterministic_and_rejects_artifact_leakage() -> None:
    records = [
        CandidateResult(str(index), "validation", "split", score, f"hash-{index}")
        for index, score in enumerate((0.5, 0.8, 0.8, 0.7))
    ]
    selected = select_validation_candidate(records)
    assert selected.candidate_id == "1"
    assert len(validation_indices(100, task_index=2)) == 10
    assert validation_indices(100, task_index=2) == validation_indices(
        100, task_index=2
    )
    leaked = list(records)
    leaked[0] = CandidateResult(
        "0", "validation", "split", 0.5, "hash-0", "runs/test/metrics.json"
    )
    with pytest.raises(ValueError, match="test artifact"):
        select_validation_candidate(leaked)


def test_validation_budgets_have_four_candidates_and_fixed_methods_skip_metrics() -> (
    None
):
    assert all(len(candidates) == 4 for candidates in VALIDATION_GRIDS.values())
    record = fixed_official_selection("seq_lora", "config-hash")
    assert record.selection_mode == "fixed_official"
    assert record.scores == ()


def test_manifest_protocol_update_is_atomic_and_preserves_config_hash(
    tmp_path: Path,
) -> None:
    config = {"experiment": {"name": "audit"}, "seed": 42}
    store = RunStore(tmp_path, "run", config)
    store.initialize()
    store.update_manifest({"protocol": {"wall_time_seconds": 12.5}})
    manifest = json.loads((store.root / "manifest.json").read_text())
    assert manifest["config_hash"] == config_hash(config)
    assert manifest["protocol"]["wall_time_seconds"] == 12.5
    with pytest.raises(ValueError, match="config_hash"):
        store.update_manifest({"config_hash": "changed"})
