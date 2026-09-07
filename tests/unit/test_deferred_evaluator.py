import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from sfor_cl.config.schema import (
    BenchmarkConfig,
    ExperimentConfig,
    RootConfig,
    TaskConfig,
)
from sfor_cl.evaluation.evaluator import write_score_matrix
from sfor_cl.runtime.manifest import RunStore, stable_run_id
from sfor_cl.training import deferred_evaluator
from sfor_cl.training.deferred_evaluator import (
    evaluate_deferred_checkpoints,
    validate_deferred_run,
    validate_evaluation_deployment,
)


def _config(tmp_path: Path) -> RootConfig:
    return RootConfig(
        benchmark=BenchmarkConfig(
            name="tiny",
            tasks=(
                TaskConfig("task_a", "class_accuracy", labels=("0", "1")),
                TaskConfig("task_b", "class_accuracy", labels=("0", "1")),
            ),
        ),
        experiment=ExperimentConfig(
            name="deferred-test",
            output_root=str(tmp_path),
            stage_evaluation=False,
        ),
    )


def _trained_store(tmp_path: Path, config: RootConfig) -> RunStore:
    from dataclasses import asdict

    mapping = asdict(config)
    store = RunStore(tmp_path, stable_run_id(mapping), mapping)
    store.initialize()
    for index, task in enumerate(config.benchmark.tasks):
        store.write_stage(
            index,
            task.name,
            {},
            artifacts=lambda stage, index=index: (
                stage / "training_state.pt"
            ).write_bytes(f"checkpoint-{index}".encode()),
        )
    store.finalize(status="trained")
    return store


def _deployment_record(tmp_path: Path) -> Path:
    marker = tmp_path / "source.txt"
    marker.write_text("deployed source\n", encoding="utf-8")
    tracked = [
        {
            "path": marker.name,
            "git_blob": "4" * 40,
            "sha256": hashlib.sha256(marker.read_bytes()).hexdigest(),
            "size": marker.stat().st_size,
        }
    ]
    path = tmp_path / "DEPLOYMENT.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "commit_sha": "1" * 40,
                "tree_sha": "2" * 40,
                "archive_sha256": "3" * 64,
                "tracked_file_manifest_sha256": hashlib.sha256(
                    json.dumps(tracked, sort_keys=True, separators=(",", ":")).encode()
                ).hexdigest(),
                "tracked_files": tracked,
            }
        ),
        encoding="utf-8",
    )
    return path


def test_deferred_validation_requires_trained_deferred_run(tmp_path: Path) -> None:
    config = _config(tmp_path)
    store = _trained_store(tmp_path, config)

    stages, hashes = validate_deferred_run(store, config)

    assert [stage.task_name for stage in stages] == ["task_a", "task_b"]
    assert set(hashes) == {"stage_01", "stage_02"}
    assert all(len(value) == 64 for value in hashes.values())

    manifest_path = store.root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["status"] = "running"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(RuntimeError, match="trained"):
        validate_deferred_run(store, config)

    inline = replace(
        config, experiment=replace(config.experiment, stage_evaluation=True)
    )
    with pytest.raises(ValueError, match="deferred"):
        validate_deferred_run(store, inline)


def test_deferred_validation_rejects_checkpoint_transfer_corruption(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    store = _trained_store(tmp_path, config)
    checkpoint = store.root / "stages" / "stage_02" / "training_state.pt"
    checkpoint.write_bytes(b"corrupted-after-training")

    with pytest.raises(RuntimeError, match="training checksum"):
        validate_deferred_run(store, config)


def test_deferred_evaluation_requires_the_recorded_deployment(tmp_path: Path) -> None:
    record = _deployment_record(tmp_path)
    config = _config(tmp_path)
    experiment = replace(
        config.experiment,
        deployment_commit="1" * 40,
        deployment_tree="2" * 40,
        deployment_archive_sha256="3" * 64,
    )

    validate_evaluation_deployment(replace(config, experiment=experiment), record)

    mismatch = replace(experiment, deployment_tree="9" * 40)
    with pytest.raises(RuntimeError, match="deployment identity"):
        validate_evaluation_deployment(replace(config, experiment=mismatch), record)


def test_deferred_evaluation_resumes_cells_and_finalizes_once(tmp_path: Path) -> None:
    config = _config(tmp_path)
    store = _trained_store(tmp_path, config)
    restored: list[int] = []
    evaluated: list[tuple[int, str]] = []
    interrupt_once = True

    def restore(stage: object) -> None:
        restored.append(stage.stage_index)  # type: ignore[attr-defined]

    def evaluate(stage_index: int, task_name: str):
        nonlocal interrupt_once
        if len(evaluated) == 2 and interrupt_once:
            interrupt_once = False
            raise InterruptedError("simulated evaluator interruption")
        evaluated.append((stage_index, task_name))
        score = 0.8 - stage_index * 0.1 + (0.05 if task_name == "task_b" else 0.0)
        return score, [{"task": task_name}], 0

    with pytest.raises(InterruptedError):
        evaluate_deferred_checkpoints(
            store,
            config,
            restore_stage=restore,
            evaluate_task=evaluate,
        )

    matrix = evaluate_deferred_checkpoints(
        store,
        config,
        restore_stage=restore,
        evaluate_task=evaluate,
    )

    np.testing.assert_allclose(
        matrix,
        np.array([[0.8, np.nan], [0.7, 0.75]]),
        equal_nan=True,
    )
    assert evaluated == [(0, "task_a"), (1, "task_a"), (1, "task_b")]
    assert restored == [0, 1, 1]
    manifest = json.loads((store.root / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "complete"
    assert set(manifest["deferred_evaluation"]["checkpoint_sha256"]) == {
        "stage_01",
        "stage_02",
    }
    assert (store.root / "metrics" / "task_score_matrix.csv").is_file()
    assert (store.root / "metrics" / "summary.json").is_file()

    with pytest.raises(RuntimeError, match="already complete"):
        evaluate_deferred_checkpoints(
            store,
            config,
            restore_stage=restore,
            evaluate_task=evaluate,
        )


def test_deferred_finalization_recovers_one_matching_metric_artifact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(tmp_path)
    store = _trained_store(tmp_path, config)

    def evaluate(stage_index: int, task_name: str):
        return 0.8 - stage_index * 0.1, [{"task": task_name}], 0

    real_publish = deferred_evaluator._publish_metrics
    monkeypatch.setattr(
        deferred_evaluator,
        "_publish_metrics",
        lambda store, tasks, matrix: (_ for _ in ()).throw(
            InterruptedError("simulated finalization interruption")
        ),
    )
    with pytest.raises(InterruptedError, match="finalization"):
        evaluate_deferred_checkpoints(
            store,
            config,
            restore_stage=lambda stage: None,
            evaluate_task=evaluate,
        )
    monkeypatch.setattr(deferred_evaluator, "_publish_metrics", real_publish)
    stage_two_score = 0.8 - 0.1
    expected = np.array([[0.8, np.nan], [stage_two_score, stage_two_score]])
    matrix_path = store.root / "metrics" / "task_score_matrix.csv"
    write_score_matrix(matrix_path, ("task_a", "task_b"), expected)
    matrix_path.with_name("summary.json").unlink()

    actual = evaluate_deferred_checkpoints(
        store,
        config,
        restore_stage=lambda stage: None,
        evaluate_task=lambda stage, task: pytest.fail("completed cell reran"),
    )

    np.testing.assert_allclose(actual, expected, equal_nan=True)
    assert matrix_path.is_file()
    assert matrix_path.with_name("summary.json").is_file()


def test_deferred_resume_rejects_a_missing_prediction_artifact(tmp_path: Path) -> None:
    config = _config(tmp_path)
    store = _trained_store(tmp_path, config)
    calls = 0

    def evaluate(stage_index: int, task_name: str):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise InterruptedError("simulated interruption")
        return 0.8, [{"task": task_name, "stage": stage_index}], 0

    with pytest.raises(InterruptedError):
        evaluate_deferred_checkpoints(
            store,
            config,
            restore_stage=lambda stage: None,
            evaluate_task=evaluate,
        )


def test_deferred_resume_rejects_a_changed_nonempty_prediction(tmp_path: Path) -> None:
    config = _config(tmp_path)
    store = _trained_store(tmp_path, config)
    calls = 0

    def evaluate(stage_index: int, task_name: str):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise InterruptedError("simulated interruption")
        return 0.8, [{"task": task_name, "stage": stage_index}], 0

    with pytest.raises(InterruptedError):
        evaluate_deferred_checkpoints(
            store,
            config,
            restore_stage=lambda stage: None,
            evaluate_task=evaluate,
        )
    prediction = store.root / "predictions" / "stage_01_task_a.jsonl"
    prediction.write_text('{"task":"task_a","replacement":true}\n', encoding="utf-8")

    with pytest.raises(RuntimeError, match="prediction checksum"):
        evaluate_deferred_checkpoints(
            store,
            config,
            restore_stage=lambda stage: None,
            evaluate_task=evaluate,
        )
    (store.root / "predictions" / "stage_01_task_a.jsonl").unlink()

    with pytest.raises(RuntimeError, match="prediction"):
        evaluate_deferred_checkpoints(
            store,
            config,
            restore_stage=lambda stage: None,
            evaluate_task=evaluate,
        )
