import json
from pathlib import Path

import pytest

from sfor_cl.config.presets import compose_paper_config
from sfor_cl.methods.provenance import MAIN_PROVENANCE
from sfor_cl.runtime.manifest import RunStore, config_hash
from sfor_cl.runtime.revision_experiments import expand_revision_recipe
from sfor_cl.runtime.slice_runner import select_cells
from sfor_cl.runtime.validation_selection import (
    VALIDATION_GRIDS,
    CandidateResult,
    apply_validation_selection_lock,
    build_validation_selection_lock,
    fixed_official_selection,
    require_main_selection,
    select_validation_candidate,
    validation_indices,
    validation_split_metadata,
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
    assert len(MAIN_PROVENANCE) == 16
    assert MAIN_PROVENANCE["inc_lora"].label == "Incremental LoRA"
    assert MAIN_PROVENANCE["mature_sfor"].label == "Mature SFOR"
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


def test_validation_results_build_a_lock_and_apply_selected_main_overrides(
    tmp_path: Path,
) -> None:
    runs = tmp_path / "runs"
    runs.mkdir()
    validation_cells = expand_revision_recipe("baseline_validation")
    for index, cell in enumerate(validation_cells):
        run = runs / cell.cell_id
        (run / "metrics").mkdir(parents=True)
        method_values = {
            override.removeprefix("method.").split("=", 1)[0]: float(
                override.split("=", 1)[1]
            )
            for override in cell.overrides
        }
        resolved = {
            "method": {"name": cell.method, **method_values},
            "experiment": {
                "variant": "validation_only",
                "cell_id": cell.cell_id,
            },
        }
        (run / "manifest.json").write_text(
            json.dumps(
                {
                    "status": "complete",
                    "config_hash": config_hash(resolved),
                    "validation": {
                        "split_kind": "validation",
                        "split_hash": "shared-split",
                    },
                }
            ),
            encoding="utf-8",
        )
        (run / "resolved_config.yaml").write_text(
            json.dumps(resolved),
            encoding="utf-8",
        )
        candidate_index = index % 4
        (run / "metrics" / "summary.json").write_text(
            json.dumps({"aa": float(candidate_index)}), encoding="utf-8"
        )

    lock_path = tmp_path / "selection.json"
    lock = build_validation_selection_lock(runs, lock_path)
    main = select_cells(
        "main",
        model="qwen3_4b_base",
        benchmark="standard_cl_4",
        order="order_1",
        seed=42,
    )
    selected = apply_validation_selection_lock(main, lock_path)

    assert lock_path.is_file()
    assert len(lock["methods"]) == 16
    assert lock["methods"]["inc_lora"]["selection_mode"] == "fixed_official"
    assert lock["methods"]["mature_sfor"]["selection_mode"] == "fixed_official"
    assert lock["methods"]["ewc"]["selection_mode"] == "validation_selected"
    assert "method.ewc_lambda=10000.0" in next(
        cell.overrides for cell in selected if cell.method == "ewc"
    )
    assert "experiment.selection_mode=fixed_official" in next(
        cell.overrides for cell in selected if cell.method == "seq_lora"
    )
    ewc = next(cell for cell in selected if cell.method == "ewc")
    assert 'experiment.selection_candidate_id="3"' in ewc.overrides
    assert any(
        override.startswith("experiment.selection_config_hash=")
        for override in ewc.overrides
    )
    assert 'experiment.validation_split_hash="shared-split"' in ewc.overrides

    selected_config = compose_paper_config(ewc.command().split()[4:])
    assert isinstance(selected_config.experiment.selection_candidate_id, str)
    assert isinstance(selected_config.experiment.selection_config_hash, str)
    assert isinstance(selected_config.experiment.validation_split_hash, str)
    require_main_selection(selected_config)


def test_main_selection_lock_rejects_missing_or_incomplete_files(
    tmp_path: Path,
) -> None:
    cells = select_cells(
        "main",
        model="qwen3_4b_base",
        benchmark="standard_cl_4",
        order="order_1",
        seed=42,
    )
    with pytest.raises(FileNotFoundError, match="selection lock"):
        apply_validation_selection_lock(cells, tmp_path / "missing.json")
    incomplete = tmp_path / "incomplete.json"
    incomplete.write_text(json.dumps({"schema_version": 1, "methods": {}}))
    with pytest.raises(ValueError, match="all 16"):
        apply_validation_selection_lock(cells, incomplete)


def test_validation_lock_rejects_incomplete_and_nonfinite_candidate_runs(
    tmp_path: Path,
) -> None:
    runs = tmp_path / "runs"
    run = runs / "candidate"
    (run / "metrics").mkdir(parents=True)
    resolved = {
        "method": {"name": "ewc", "ewc_lambda": 10.0},
        "experiment": {"variant": "validation_only", "cell_id": "candidate"},
    }
    (run / "resolved_config.yaml").write_text(json.dumps(resolved), encoding="utf-8")
    (run / "manifest.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "config_hash": config_hash(resolved),
                "validation": {
                    "split_kind": "validation",
                    "split_hash": "split",
                },
            }
        ),
        encoding="utf-8",
    )
    (run / "metrics" / "summary.json").write_text(
        json.dumps({"aa": float("nan")}), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="finite"):
        build_validation_selection_lock(runs, tmp_path / "selection.json")


def test_main_runner_requires_audited_selection_metadata() -> None:
    config = compose_paper_config(
        [
            "experiment=revision/main",
            "method=ewc",
            "experiment.variant=main_outcomes",
        ]
    )
    with pytest.raises(ValueError, match="selection lock"):
        require_main_selection(config)


def test_validation_split_metadata_hashes_task_names_and_indices() -> None:
    first = validation_split_metadata(
        (("task_a", (1, 3)), ("task_b", (0, 2))), seed=42, fraction=0.1
    )
    second = validation_split_metadata(
        (("task_a", (1, 3)), ("task_b", (0, 2))), seed=42, fraction=0.1
    )
    changed = validation_split_metadata(
        (("task_a", (1, 3)), ("task_b", (0, 1))), seed=42, fraction=0.1
    )
    assert first == second
    assert first["split_kind"] == "validation"
    assert first["split_hash"] != changed["split_hash"]
