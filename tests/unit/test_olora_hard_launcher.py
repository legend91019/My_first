import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from scripts.run_olora_hard_protection_v1 import (
    build_cell_manifest,
    prepare_launch,
    write_cell_manifest,
)
from sfor_cl.runtime.revision_experiments import (
    expand_olora_hard_protection_bridge_v1,
    expand_olora_hard_protection_v1,
)
from sfor_cl.runtime.validation_selection import apply_deployment_identity

ROOT = Path(__file__).parents[2]
IDENTITY = {
    "commit_sha": "1" * 40,
    "tree_sha": "2" * 40,
    "archive_sha256": "3" * 64,
}


def test_yaml_mirrors_describe_the_exact_formal_and_bridge_cohorts() -> None:
    formal = yaml.safe_load(
        (ROOT / "configs/experiment/revision/olora_hard_protection_v1.yaml").read_text(
            encoding="utf-8"
        )
    )
    bridge = yaml.safe_load(
        (
            ROOT / "configs/experiment/revision/olora_hard_protection_bridge_v1.yaml"
        ).read_text(encoding="utf-8")
    )

    assert formal["cell_count"] == 12
    assert formal["seeds"] == [38, 42, 2026]
    assert formal["stage_evaluation"] is False
    assert formal["cohorts"] == [
        {
            "name": "main_completion",
            "methods": ["olora_hard_only"],
            "orders": ["order_2", "order_3"],
        },
        {
            "name": "nested_ablation",
            "methods": ["olora_retraction_only", "olora_retraction_projection"],
            "orders": ["order_1"],
        },
    ]
    assert bridge["cell_count"] == 1
    assert bridge["max_tasks"] == 2
    assert bridge["train_sample_cap"] == 64
    assert bridge["test_sample_cap"] == 32
    assert bridge["stage_evaluation"] is False


def test_launch_manifest_has_exact_ids_hashes_and_no_effective_loss() -> None:
    cells = apply_deployment_identity(expand_olora_hard_protection_v1(), IDENTITY)

    manifest = build_cell_manifest(cells, Path("/runs/formal"))

    assert manifest["schema_version"] == 1
    assert manifest["cell_count"] == 12
    assert len({cell["cell_id"] for cell in manifest["cells"]}) == 12
    assert len({cell["run_id"] for cell in manifest["cells"]}) == 12
    assert all(len(cell["config_hash"]) == 64 for cell in manifest["cells"])
    assert all(
        cell["resolved_config"]["method"]["bsr_effective_weight"] == 0.0
        for cell in manifest["cells"]
    )
    assert all(
        cell["resolved_config"]["experiment"]["stage_evaluation"] is False
        for cell in manifest["cells"]
    )
    assert {cell["method"] for cell in manifest["cells"]} == {
        "olora_hard_only",
        "olora_retraction_only",
        "olora_retraction_projection",
    }
    payload_hash = hashlib.sha256(
        json.dumps(manifest["cells"], sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    assert manifest["cells_sha256"] == payload_hash


def test_bridge_manifest_is_one_resumable_training_cell() -> None:
    cells = apply_deployment_identity(
        expand_olora_hard_protection_bridge_v1(), IDENTITY
    )

    manifest = build_cell_manifest(cells, Path("/runs/bridge"))

    assert manifest["cell_count"] == 1
    config = manifest["cells"][0]["resolved_config"]
    assert config["experiment"]["max_tasks"] == 2
    assert config["experiment"]["train_sample_cap"] == 64
    assert config["experiment"]["test_sample_cap"] == 32


def test_bridge_dry_run_does_not_require_private_deployment_record(
    tmp_path: Path,
) -> None:
    process = subprocess.run(
        [
            sys.executable,
            "scripts/run_olora_hard_protection_v1.py",
            "--phase",
            "bridge",
            "--deployment-record",
            str(tmp_path / "missing_DEPLOYMENT.json"),
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert process.returncode == 0, process.stderr
    assert "selected_cells=1" in process.stdout
    assert "olora_hard_protection_bridge_v1" in process.stdout


def test_filtered_launch_keeps_the_full_cohort_manifest() -> None:
    cells, manifest = prepare_launch(
        "formal",
        IDENTITY,
        Path("/runs/formal"),
        method="olora_hard_only",
        order="order_2",
        seed=None,
    )

    assert len(cells) == 3
    assert {cell.order for cell in cells} == {"order_2"}
    assert manifest["cell_count"] == 12


def test_cell_manifest_refuses_to_replace_a_different_contract(
    tmp_path: Path,
) -> None:
    cells = apply_deployment_identity(expand_olora_hard_protection_v1(), IDENTITY)
    manifest = build_cell_manifest(cells, Path("/runs/formal"))
    path = tmp_path / "cells.json"
    write_cell_manifest(path, manifest)

    changed = dict(manifest)
    changed["cells_sha256"] = "0" * 64
    with pytest.raises(RuntimeError, match="different cell manifest"):
        write_cell_manifest(path, changed)
