import json
from pathlib import Path

from sfor_cl.runtime.mmlu_experiments import (
    MMLUCheckpoint,
    MMLU_NAMESPACE,
    build_mmlu_jobs,
    completed_result_matches,
    read_deployment_identity,
)


def _checkpoint(method: str, seed: int, root: Path) -> MMLUCheckpoint:
    source = root / f"{method}-{seed}"
    return MMLUCheckpoint(method, seed, source, source / "stages/stage_04/adapter")


def test_build_jobs_has_one_base_and_twelve_checkpoint_evaluations(tmp_path):
    checkpoints = tuple(
        _checkpoint(method, seed, tmp_path)
        for method in ("seq_lora", "olora", "projected_lora", "sfor")
        for seed in (42, 2026, 38)
    )

    jobs = build_mmlu_jobs(checkpoints)

    assert MMLU_NAMESPACE == "mmlu_general_ability_v1"
    assert len(jobs) == 13
    assert jobs[0].cell_id == "qwen3_8b_base-before_cl"
    assert jobs[0].checkpoint is None
    assert jobs[-1].cell_id == "sfor-order_1-s38"


def test_skip_requires_complete_result_with_exact_contract(tmp_path):
    contract = {"namespace": MMLU_NAMESPACE, "asset_hash": "asset-a"}
    (tmp_path / "manifest.json").write_text(
        json.dumps({"status": "complete", "contract": contract}), encoding="utf-8"
    )
    (tmp_path / "metrics.json").write_text("{}", encoding="utf-8")

    assert completed_result_matches(tmp_path, contract)
    assert not completed_result_matches(
        tmp_path, {"namespace": MMLU_NAMESPACE, "asset_hash": "asset-b"}
    )


def test_deployment_identity_is_read_from_frozen_record(tmp_path):
    record = tmp_path / "DEPLOYMENT.json"
    record.write_text(
        json.dumps({"commit": "abc123", "tree": "tree123", "archive_sha256": "sha123"}),
        encoding="utf-8",
    )

    assert read_deployment_identity(record) == {
        "commit": "abc123",
        "tree": "tree123",
        "archive_sha256": "sha123",
    }
