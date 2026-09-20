import json
import os
import random
import tempfile
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import numpy as np

from sfor_cl.config.load import config_from_mapping
from sfor_cl.config.schema import RootConfig
from sfor_cl.evaluation.evaluator import write_predictions, write_score_matrix
from sfor_cl.methods.registry import create_method
from sfor_cl.models.factory import load_model_and_tokenizer
from sfor_cl.runtime.assets import file_sha256
from sfor_cl.runtime.manifest import RunStore, StageRecord, atomic_json, config_hash
from sfor_cl.runtime.validation_selection import load_deployment_identity
from sfor_cl.training.checkpoint import load_stage

EvaluationResult = tuple[float, list[dict[str, Any]], int]


def _tasks(config: RootConfig) -> tuple[str, ...]:
    names = tuple(task.name for task in config.benchmark.tasks)
    return names[: config.experiment.max_tasks or len(names)]


def validate_deferred_run(
    store: RunStore, config: RootConfig
) -> tuple[tuple[StageRecord, ...], dict[str, str]]:
    if config.experiment.stage_evaluation:
        raise ValueError("deferred evaluation requires stage_evaluation=false")
    mapping = asdict(config)
    store.assert_resumable(mapping)
    manifest = json.loads((store.root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") == "complete":
        raise RuntimeError("deferred evaluation is already complete")
    if manifest.get("status") != "trained":
        raise RuntimeError("deferred evaluation requires a trained run")
    tasks = _tasks(config)
    stages = store.completed_stages()
    if len(stages) != len(tasks):
        raise RuntimeError(
            f"trained run has {len(stages)} stages, expected {len(tasks)}"
        )
    if tuple(stage.task_name for stage in stages) != tasks:
        raise RuntimeError("checkpoint stage tasks differ from the configured sequence")
    hashes = {
        f"stage_{stage.stage_index + 1:02d}": file_sha256(
            stage.path / "training_state.pt"
        )
        for stage in stages
    }
    checksums_path = store.root / "checksums.json"
    if not checksums_path.is_file():
        raise RuntimeError("trained run has no training checksums")
    training_checksums = cast(
        dict[str, str], json.loads(checksums_path.read_text(encoding="utf-8"))
    )
    for stage_key, actual in hashes.items():
        relative = f"stages/{stage_key}/training_state.pt"
        if training_checksums.get(relative) != actual:
            raise RuntimeError(f"checkpoint differs from training checksum: {relative}")
    return stages, hashes


def validate_evaluation_deployment(config: RootConfig, path: Path) -> None:
    actual = load_deployment_identity(path)
    expected = {
        "commit_sha": config.experiment.deployment_commit,
        "tree_sha": config.experiment.deployment_tree,
        "archive_sha256": config.experiment.deployment_archive_sha256,
    }
    if actual != expected:
        raise RuntimeError(
            "evaluation deployment identity differs from the trained run"
        )


def _new_state(
    config: RootConfig, tasks: tuple[str, ...], checkpoint_hashes: dict[str, str]
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "status": "running",
        "config_hash": config_hash(asdict(config)),
        "tasks": list(tasks),
        "checkpoint_sha256": checkpoint_hashes,
        "scores": {},
        "label_audit": {},
        "prediction_artifacts": {},
        "evaluation_costs": [],
    }


def _load_state(
    store: RunStore,
    config: RootConfig,
    tasks: tuple[str, ...],
    checkpoint_hashes: dict[str, str],
) -> dict[str, Any]:
    path = store.root / "metrics" / "deferred_evaluation_state.json"
    if not path.is_file():
        return _new_state(config, tasks, checkpoint_hashes)
    state = cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))
    expected = {
        "config_hash": config_hash(asdict(config)),
        "tasks": list(tasks),
        "checkpoint_sha256": checkpoint_hashes,
    }
    for key, value in expected.items():
        if state.get(key) != value:
            raise RuntimeError(f"deferred evaluation state has a different {key}")
    return state


def _matrix_from_state(
    store: RunStore, state: dict[str, Any], tasks: tuple[str, ...]
) -> np.ndarray:
    matrix = np.full((len(tasks), len(tasks)), np.nan, dtype=np.float64)
    scores = state.get("scores", {})
    artifacts = state.get("prediction_artifacts", {})
    if not isinstance(scores, dict):
        raise RuntimeError("deferred evaluation scores must be a mapping")
    if not isinstance(artifacts, dict):
        raise RuntimeError("deferred evaluation prediction metadata must be a mapping")
    for stage_index in range(len(tasks)):
        stage_key = f"stage_{stage_index + 1:02d}"
        stage_scores = scores.get(stage_key, {})
        if not isinstance(stage_scores, dict):
            raise RuntimeError(f"deferred evaluation {stage_key} scores are invalid")
        for task_index in range(stage_index + 1):
            task_name = tasks[task_index]
            if task_name not in stage_scores:
                continue
            score = float(stage_scores[task_name])
            if not np.isfinite(score):
                raise RuntimeError("deferred evaluation contains a non-finite score")
            prediction = store.root / "predictions" / f"{stage_key}_{task_name}.jsonl"
            if not prediction.is_file() or prediction.stat().st_size == 0:
                raise RuntimeError(
                    f"deferred evaluation prediction is missing for "
                    f"{stage_key}/{task_name}"
                )
            artifact = artifacts.get(stage_key, {}).get(task_name)
            expected_path = prediction.relative_to(store.root).as_posix()
            if not isinstance(artifact, dict) or artifact.get("path") != expected_path:
                raise RuntimeError(
                    f"deferred evaluation prediction metadata differs for "
                    f"{stage_key}/{task_name}"
                )
            if artifact.get("sha256") != file_sha256(prediction):
                raise RuntimeError(
                    f"deferred evaluation prediction checksum differs for "
                    f"{stage_key}/{task_name}"
                )
            try:
                records = [
                    json.loads(line)
                    for line in prediction.read_text(encoding="utf-8").splitlines()
                ]
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"deferred evaluation prediction JSONL is invalid for "
                    f"{stage_key}/{task_name}"
                ) from exc
            audit = state.get("label_audit", {}).get(stage_key, {}).get(task_name)
            if (
                not isinstance(audit, dict)
                or artifact.get("rows") != len(records)
                or audit.get("rows") != len(records)
                or any(
                    not isinstance(record, dict)
                    or record.get("task") != task_name
                    or record.get("parse_failures_in_task") != audit.get("failures")
                    for record in records
                )
            ):
                raise RuntimeError(
                    f"deferred evaluation prediction content differs for "
                    f"{stage_key}/{task_name}"
                )
            matrix[stage_index, task_index] = score
    return matrix


def _publish_metrics(
    store: RunStore, tasks: tuple[str, ...], matrix: np.ndarray
) -> None:
    metrics_root = store.root / "metrics"
    with tempfile.TemporaryDirectory(
        prefix=".deferred-", dir=metrics_root
    ) as directory:
        staged_root = Path(directory)
        write_score_matrix(staged_root / "task_score_matrix.csv", tasks, matrix)
        for name in ("task_score_matrix.csv", "summary.json"):
            staged = staged_root / name
            target = metrics_root / name
            if target.exists() and (
                not target.is_file() or file_sha256(target) != file_sha256(staged)
            ):
                raise RuntimeError(
                    f"existing completed metrics differ at {name}; refusing overwrite"
                )
        for name in ("task_score_matrix.csv", "summary.json"):
            staged = staged_root / name
            target = metrics_root / name
            if not target.exists():
                os.replace(staged, target)


def _write_predictions_atomic(path: Path, records: list[dict[str, Any]]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    write_predictions(temporary, records)
    os.replace(temporary, path)


def evaluate_deferred_checkpoints(
    store: RunStore,
    config: RootConfig,
    *,
    restore_stage: Callable[[StageRecord], None],
    evaluate_task: Callable[[int, str], EvaluationResult],
) -> np.ndarray:
    stages, checkpoint_hashes = validate_deferred_run(store, config)
    tasks = _tasks(config)
    state_path = store.root / "metrics" / "deferred_evaluation_state.json"
    state = _load_state(store, config, tasks, checkpoint_hashes)
    matrix = _matrix_from_state(store, state, tasks)
    store.update_manifest(
        {
            "deferred_evaluation": {
                "status": "running",
                "checkpoint_sha256": checkpoint_hashes,
            }
        }
    )
    for stage in stages:
        missing = [
            task_index
            for task_index in range(stage.stage_index + 1)
            if not np.isfinite(matrix[stage.stage_index, task_index])
        ]
        if not missing:
            continue
        restore_stage(stage)
        stage_key = f"stage_{stage.stage_index + 1:02d}"
        for task_index in missing:
            task_name = tasks[task_index]
            started = time.perf_counter()
            score, records, failures = evaluate_task(stage.stage_index, task_name)
            duration = time.perf_counter() - started
            if not np.isfinite(score) or not records:
                raise RuntimeError("deferred evaluation produced invalid task results")
            for record in records:
                record["parse_failures_in_task"] = failures
            prediction_path = (
                store.root / "predictions" / f"{stage_key}_{task_name}.jsonl"
            )
            _write_predictions_atomic(prediction_path, records)
            matrix[stage.stage_index, task_index] = score
            state.setdefault("scores", {}).setdefault(stage_key, {})[task_name] = score
            audit = {
                "failures": failures,
                "rows": len(records),
                "illegal_label_rate": failures / len(records),
            }
            state.setdefault("label_audit", {}).setdefault(stage_key, {})[task_name] = (
                audit
            )
            state.setdefault("prediction_artifacts", {}).setdefault(stage_key, {})[
                task_name
            ] = {
                "path": prediction_path.relative_to(store.root).as_posix(),
                "sha256": file_sha256(prediction_path),
                "rows": len(records),
            }
            state.setdefault("evaluation_costs", []).append(
                {
                    "stage_index": stage.stage_index,
                    "task": task_name,
                    "wall_time_seconds": duration,
                }
            )
            atomic_json(state_path, state)

    if not np.isfinite(matrix[np.tril_indices(len(tasks))]).all():
        raise RuntimeError("deferred evaluation ended with missing learned-task scores")
    _publish_metrics(store, tasks, matrix)
    state["status"] = "complete"
    atomic_json(state_path, state)
    store.update_manifest(
        {
            "label_audit": state["label_audit"],
            "resource_costs": {"evaluation": state["evaluation_costs"]},
            "deferred_evaluation": {
                "status": "complete",
                "checkpoint_sha256": checkpoint_hashes,
            },
        }
    )
    store.finalize()
    return matrix


def run_deferred_evaluation(run_root: Path, deployment_record: Path) -> int:
    resolved_path = run_root / "resolved_config.yaml"
    mapping = json.loads(resolved_path.read_text(encoding="utf-8"))
    config = config_from_mapping(mapping)
    store = RunStore(run_root.parent, run_root.name, mapping)
    validate_evaluation_deployment(config, deployment_record)
    validate_deferred_run(store, config)

    from sfor_cl.training.runner import (
        _evaluate_task,
        _load_splits,
        model_requires_cuda_move,
        preflight_assets,
    )

    preflight_assets(config)
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for deferred evaluation") from exc
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    model, tokenizer = load_model_and_tokenizer(
        config.model, config.method, config.trainer.precision
    )
    if torch.cuda.is_available() and model_requires_cuda_move(model):
        model.to("cuda")
    _, test_rows, _ = _load_splits(config, tokenizer)
    strategy = create_method(config.method.name, config.method, seed=config.seed)
    task_specs = {task.name: task for task in config.benchmark.tasks}

    def restore(stage: StageRecord) -> None:
        load_stage(model, strategy, stage)

    def evaluate(stage_index: int, task_name: str) -> EvaluationResult:
        del stage_index
        return _evaluate_task(
            model,
            tokenizer,
            task_specs[task_name],
            test_rows[task_name],
            config.evaluation.max_new_tokens,
            config.evaluation.batch_size,
            config.evaluation.decoding,
            config.benchmark.prompt_template,
        )

    evaluate_deferred_checkpoints(
        store,
        config,
        restore_stage=restore,
        evaluate_task=evaluate,
    )
    print(store.root)
    return 0
