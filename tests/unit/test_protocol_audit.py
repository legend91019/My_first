import json
from dataclasses import asdict
from pathlib import Path

import pytest

from sfor_cl.config.presets import compose_paper_config
from sfor_cl.methods.provenance import MAIN_PROVENANCE
from sfor_cl.runtime.manifest import RunStore, config_hash
from sfor_cl.runtime.revision_experiments import expand_revision_recipe
from sfor_cl.runtime.slice_runner import select_cells
from sfor_cl.runtime.validation_selection import (
    EXCLUDED_MAIN_METHODS,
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


DEPLOYMENT_IDENTITY = {
    "commit_sha": "1" * 40,
    "tree_sha": "2" * 40,
    "archive_sha256": "3" * 64,
}


def _deployment_overrides() -> tuple[str, ...]:
    return tuple(
        f"experiment.deployment_{name.removesuffix('_sha')}={json.dumps(value)}"
        for name, value in DEPLOYMENT_IDENTITY.items()
    )


def _seal_selection_lock(lock: dict[str, object]) -> None:
    lock["contract_hash"] = config_hash(
        {
            key: value
            for key, value in lock.items()
            if key not in {"methods", "contract_hash", "lock_hash"}
        }
    )
    lock["lock_hash"] = config_hash(
        {key: value for key, value in lock.items() if key != "lock_hash"}
    )


def _write_complete_validation_runs(runs: Path) -> dict[str, object]:
    runs.mkdir()
    split = validation_split_metadata(
        (
            ("dbpedia", tuple(range(1_000))),
            ("amazon", tuple(range(500))),
            ("yahoo", tuple(range(1_000))),
            ("agnews", tuple(range(400))),
        ),
        seed=42,
        fraction=0.1,
    )
    for index, cell in enumerate(expand_revision_recipe("baseline_validation")):
        run = runs / cell.cell_id
        (run / "metrics").mkdir(parents=True)
        resolved_config = compose_paper_config(
            [*cell.command().split()[4:], *_deployment_overrides()]
        )
        resolved = asdict(resolved_config)
        (run / "manifest.json").write_text(
            json.dumps(
                {
                    "status": "complete",
                    "config_hash": config_hash(resolved),
                    "protocol_contract": {
                        "protocol_hash": resolved_config.experiment.protocol_hash,
                        "asset_manifest_hash": (
                            resolved_config.experiment.asset_manifest_hash
                        ),
                        "tasks": [
                            task.name for task in resolved_config.benchmark.tasks
                        ],
                        "prompt_template": (
                            resolved_config.benchmark.prompt_template
                        ),
                        "evaluation_decoding": resolved_config.evaluation.decoding,
                    },
                    "validation": split,
                }
            ),
            encoding="utf-8",
        )
        (run / "resolved_config.yaml").write_text(
            json.dumps(resolved),
            encoding="utf-8",
        )
        (run / "metrics" / "summary.json").write_text(
            json.dumps({"aa": float(index % 4)}), encoding="utf-8"
        )
    return split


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
    split = _write_complete_validation_runs(runs)

    lock_path = tmp_path / "selection.json"
    lock = build_validation_selection_lock(runs, lock_path)
    main = select_cells(
        "main",
        model="qwen3_4b_base",
        benchmark="official_cl_benchmark_v3",
        order="order_1",
        seed=42,
    )
    selected = apply_validation_selection_lock(
        main, lock_path, deployment_identity=DEPLOYMENT_IDENTITY
    )

    assert lock_path.is_file()
    assert lock["schema_version"] == 3
    assert lock["benchmark"] == "official_cl_benchmark_v3"
    assert lock["protocol_hash"] == "official_cl_benchmark_v3"
    assert len(lock["asset_manifest_hash"]) == 64
    assert lock["validation_split"] == split
    assert lock["deployment_identity"] == DEPLOYMENT_IDENTITY
    assert lock["validation_axes"] == {
        "model": "qwen3_4b_base",
        "order": "order_1",
        "seed": 42,
    }
    assert len(lock["shared_config_hash"]) == 64
    assert lock["lock_hash"] == config_hash(
        {key: value for key, value in lock.items() if key != "lock_hash"}
    )
    assert len(lock["methods"]) == 15
    assert lock["excluded_methods"] == EXCLUDED_MAIN_METHODS
    assert lock["excluded_methods"] == {
        "cl_lora": "excluded after failed causal-LM fidelity gate"
    }
    assert len(expand_revision_recipe("baseline_validation")) == 36
    assert lock["methods"]["inc_lora"]["selection_mode"] == "fixed_official"
    assert lock["methods"]["mature_sfor"]["selection_mode"] == "fixed_official"
    assert lock["methods"]["ewc"]["selection_mode"] == "validation_selected"
    assert len(lock["methods"]["ewc"]["candidates"]) == 4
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
    assert (
        f'experiment.validation_split_hash="{split["split_hash"]}"'
        in ewc.overrides
    )
    assert 'experiment.deployment_commit="' + "1" * 40 + '"' in ewc.overrides
    assert any(
        override.startswith("experiment.selection_lock_hash=")
        for override in ewc.overrides
    )
    assert f'experiment.selection_lock_hash="{lock["lock_hash"]}"' in ewc.overrides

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
        benchmark="official_cl_benchmark_v3",
        order="order_1",
        seed=42,
    )
    with pytest.raises(FileNotFoundError, match="selection lock"):
        apply_validation_selection_lock(
            cells,
            tmp_path / "missing.json",
            deployment_identity=DEPLOYMENT_IDENTITY,
        )
    incomplete = tmp_path / "incomplete.json"
    incomplete.write_text(json.dumps({"schema_version": 1, "methods": {}}))
    with pytest.raises(ValueError, match="schema 3"):
        apply_validation_selection_lock(
            cells, incomplete, deployment_identity=DEPLOYMENT_IDENTITY
        )


def test_selection_lock_rejects_tampered_scores_even_if_rehashed(
    tmp_path: Path,
) -> None:
    runs = tmp_path / "runs"
    _write_complete_validation_runs(runs)
    lock_path = tmp_path / "selection.json"
    lock = build_validation_selection_lock(runs, lock_path)
    cells = select_cells(
        "main",
        model="qwen3_4b_base",
        benchmark="official_cl_benchmark_v3",
        order="order_1",
        seed=42,
    )

    scores = [list(item) for item in lock["methods"]["ewc"]["scores"]]
    scores[0][1] = 99.0
    lock["methods"]["ewc"]["scores"] = scores
    _seal_selection_lock(lock)
    lock_path.write_text(json.dumps(lock), encoding="utf-8")

    with pytest.raises(ValueError, match="candidate evidence"):
        apply_validation_selection_lock(
            cells, lock_path, deployment_identity=DEPLOYMENT_IDENTITY
        )


@pytest.mark.parametrize(
    ("section", "field", "value"),
    [
        ("model", "alias", "qwen3_8b_base"),
        ("root", "seed", 2026),
        ("benchmark", "order", "order_2"),
        ("method", "rank", 16),
        ("trainer", "scheduler", "linear"),
        ("evaluation", "max_new_tokens", 51),
    ],
)
def test_validation_lock_rejects_wrong_axes_or_shared_protocol(
    tmp_path: Path,
    section: str,
    field: str,
    value: object,
) -> None:
    runs = tmp_path / "runs"
    _write_complete_validation_runs(runs)
    resolved_path = sorted(runs.glob("*/resolved_config.yaml"))[0]
    resolved = json.loads(resolved_path.read_text(encoding="utf-8"))
    if section == "root":
        resolved[field] = value
    else:
        resolved[section][field] = value
    resolved_path.write_text(json.dumps(resolved), encoding="utf-8")
    manifest_path = resolved_path.with_name("manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["config_hash"] = config_hash(resolved)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="validation (axes|shared config)"):
        build_validation_selection_lock(runs, tmp_path / "selection.json")


def test_main_selection_lock_rejects_protocol_and_deployment_mismatches(
    tmp_path: Path,
) -> None:
    runs = tmp_path / "runs"
    _write_complete_validation_runs(runs)
    lock_path = tmp_path / "selection.json"
    lock = build_validation_selection_lock(runs, lock_path)
    cells = select_cells(
        "main",
        model="qwen3_4b_base",
        benchmark="official_cl_benchmark_v3",
        order="order_1",
        seed=42,
    )

    lock["benchmark"] = "standard_cl_4"
    _seal_selection_lock(lock)
    lock_path.write_text(json.dumps(lock), encoding="utf-8")
    with pytest.raises(ValueError, match="benchmark"):
        apply_validation_selection_lock(
            cells, lock_path, deployment_identity=DEPLOYMENT_IDENTITY
        )

    lock = build_validation_selection_lock(runs, lock_path)
    lock["asset_manifest_hash"] = "4" * 64
    _seal_selection_lock(lock)
    lock_path.write_text(json.dumps(lock), encoding="utf-8")
    with pytest.raises(ValueError, match="asset"):
        apply_validation_selection_lock(
            cells, lock_path, deployment_identity=DEPLOYMENT_IDENTITY
        )

    lock = build_validation_selection_lock(runs, lock_path)
    lock["validation_split"]["split_seed"] = 2026
    _seal_selection_lock(lock)
    lock_path.write_text(json.dumps(lock), encoding="utf-8")
    with pytest.raises(ValueError, match="split"):
        apply_validation_selection_lock(
            cells, lock_path, deployment_identity=DEPLOYMENT_IDENTITY
        )

    build_validation_selection_lock(runs, lock_path)
    changed_deployment = {**DEPLOYMENT_IDENTITY, "commit_sha": "4" * 40}
    with pytest.raises(ValueError, match="deployment"):
        apply_validation_selection_lock(
            cells, lock_path, deployment_identity=changed_deployment
        )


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
