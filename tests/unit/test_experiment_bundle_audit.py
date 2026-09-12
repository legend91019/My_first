import json
from dataclasses import asdict

import numpy as np
import pandas as pd

from scripts.run_olora_hard_protection_v1 import build_cell_manifest
from sfor_cl.config.presets import compose_paper_config
from sfor_cl.evaluation.evaluator import write_score_matrix
from sfor_cl.runtime.manifest import config_hash
from sfor_cl.runtime.revision_experiments import (
    expand_olora_hard_protection_v1,
    expand_sfor_family_trace_v1,
)
from sfor_cl.runtime.validation_selection import apply_deployment_identity

IDENTITY = {
    "commit_sha": "1" * 40,
    "tree_sha": "2" * 40,
    "archive_sha256": "3" * 64,
}


def _write_complete_cell(root, cell):
    run = root / cell.cell_id
    (run / "metrics").mkdir(parents=True)
    (run / "probes").mkdir()
    (run / "stages" / "stage_01").mkdir(parents=True)
    (run / "stages" / "stage_02").mkdir()
    config = asdict(compose_paper_config(cell.command().split()[4:]))
    (run / "resolved_config.yaml").write_text(json.dumps(config), encoding="utf-8")
    (run / "manifest.json").write_text(
        json.dumps({"status": "complete", "config_hash": config_hash(config)}),
        encoding="utf-8",
    )
    (run / "metrics" / "summary.json").write_text("{}", encoding="utf-8")
    (run / "metrics" / "task_score_matrix.csv").write_text(
        "task,score\n", encoding="utf-8"
    )
    (run / "stages" / "stage_01" / "stage.json").write_text(
        json.dumps({"stage_index": 0, "task": "dbpedia"}), encoding="utf-8"
    )
    (run / "stages" / "stage_02" / "stage.json").write_text(
        json.dumps({"stage_index": 1, "task": "amazon"}), encoding="utf-8"
    )
    (run / "stages" / "stage_01" / "mechanism_anchor.safetensors").write_bytes(
        b"anchor"
    )
    (run / "probes" / "probe_manifest.json").write_text(
        json.dumps({"probe_manifest_hash": "probe"}), encoding="utf-8"
    )
    trace = pd.DataFrame(
        {
            "method": [cell.method] * 2,
            "seed": [cell.seed] * 2,
            "stage": [2, 2],
            "local_step": [0, 625],
            "probe_manifest_hash": ["probe", "probe"],
            "effective_drift_norm": [0.0, 1.0],
            "old_subspace_drift_norm": [0.0, 0.1],
        }
    )
    trace.to_parquet(run / "probes" / "task2_steps.parquet")
    trace.to_parquet(run / "probes" / "layers.parquet")


def test_audit_accepts_complete_checkpoint_excluded_bundle(tmp_path):
    from scripts.audit_experiment_bundle import audit_bundle

    cell = expand_sfor_family_trace_v1()[0]
    _write_complete_cell(tmp_path, cell)
    result = audit_bundle(tmp_path, "sfor_family_trace_v1")
    assert result["complete"] is False
    assert result["missing_cells"]
    assert cell.cell_id not in result["missing_cells"]
    assert result["cells"][0]["checkpoint_present"] is False


def test_audit_rejects_wrong_method_metadata(tmp_path):
    from scripts.audit_experiment_bundle import audit_bundle

    cell = expand_sfor_family_trace_v1()[0]
    _write_complete_cell(tmp_path, cell)
    path = tmp_path / cell.cell_id / "resolved_config.yaml"
    config = json.loads(path.read_text(encoding="utf-8"))
    config["method"]["name"] = "sfor"
    path.write_text(json.dumps(config), encoding="utf-8")
    result = audit_bundle(tmp_path, "sfor_family_trace_v1")
    assert result["complete"] is False
    assert any("method" in error for error in result["errors"])


def test_audit_requires_checksum_manifest_for_completed_cell(tmp_path):
    from scripts.audit_experiment_bundle import audit_bundle

    cell = expand_sfor_family_trace_v1()[0]
    _write_complete_cell(tmp_path, cell)
    result = audit_bundle(tmp_path, "sfor_family_trace_v1")
    assert result["complete"] is False
    assert any("checksums.json" in error for error in result["errors"])


def test_audit_emits_three_seed_summary_for_complete_olora_hard_cohort(tmp_path):
    from scripts.audit_experiment_bundle import audit_bundle

    cells = expand_olora_hard_protection_v1()
    cohort = build_cell_manifest(cells, tmp_path)
    cohort_path = tmp_path / "cells.json"
    cohort_path.write_text(json.dumps(cohort), encoding="utf-8")
    for cell, cohort_cell in zip(cells, cohort["cells"], strict=True):
        run = tmp_path / cohort_cell["run_id"]
        (run / "metrics").mkdir(parents=True)
        config = cohort_cell["resolved_config"]
        tasks = tuple(task["name"] for task in config["benchmark"]["tasks"])
        offset = {38: -0.01, 42: 0.0, 2026: 0.01}[cell.seed]
        matrix = np.asarray(
            [
                [
                    np.nan if column > stage else 0.7 + offset - stage * 0.01
                    for column in range(len(tasks))
                ]
                for stage in range(len(tasks))
            ],
            dtype=np.float64,
        )
        (run / "resolved_config.yaml").write_text(json.dumps(config), encoding="utf-8")
        (run / "manifest.json").write_text(
            json.dumps({"status": "complete", "config_hash": config_hash(config)}),
            encoding="utf-8",
        )
        (run / "checksums.json").write_text("{}", encoding="utf-8")
        write_score_matrix(run / "metrics" / "task_score_matrix.csv", tasks, matrix)

    result = audit_bundle(
        tmp_path, "olora_hard_protection_v1", cell_manifest=cohort_path
    )

    assert result["complete"] is True
    assert result["outcomes"]["cell_count"] == 12
    assert len(result["outcomes"]["groups"]) == 4


def test_audit_accepts_deployment_stamped_olora_hard_manifest(tmp_path):
    from scripts.audit_experiment_bundle import audit_bundle

    cells = apply_deployment_identity(expand_olora_hard_protection_v1(), IDENTITY)
    cohort = build_cell_manifest(cells, tmp_path)
    cohort_path = tmp_path / "deployed_cells.json"
    cohort_path.write_text(json.dumps(cohort), encoding="utf-8")
    for _cell, cohort_cell in zip(cells, cohort["cells"], strict=True):
        run = tmp_path / cohort_cell["run_id"]
        (run / "metrics").mkdir(parents=True)
        config = cohort_cell["resolved_config"]
        tasks = tuple(task["name"] for task in config["benchmark"]["tasks"])
        matrix = np.asarray(
            [
                [np.nan if column > stage else 0.7 for column in range(len(tasks))]
                for stage in range(len(tasks))
            ],
            dtype=np.float64,
        )
        (run / "resolved_config.yaml").write_text(json.dumps(config), encoding="utf-8")
        (run / "manifest.json").write_text(
            json.dumps({"status": "complete", "config_hash": config_hash(config)}),
            encoding="utf-8",
        )
        (run / "checksums.json").write_text("{}", encoding="utf-8")
        write_score_matrix(run / "metrics" / "task_score_matrix.csv", tasks, matrix)

    result = audit_bundle(
        tmp_path, "olora_hard_protection_v1", cell_manifest=cohort_path
    )

    assert result["complete"] is True
    assert result["missing_cells"] == []
    assert result["errors"] == []


def test_olora_hard_audit_requires_the_definitive_cell_manifest(tmp_path):
    from scripts.audit_experiment_bundle import audit_bundle

    result = audit_bundle(tmp_path, "olora_hard_protection_v1")

    assert result["complete"] is False
    assert any("cell manifest" in error for error in result["errors"])
