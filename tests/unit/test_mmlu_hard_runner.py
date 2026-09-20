import hashlib
import json
from pathlib import Path

import pytest

from scripts import run_mmlu_hard_protection_v1 as runner
from sfor_cl.runtime.mmlu_experiments import MMLUCheckpoint


def test_hard_runner_defaults_to_the_shared_batch_size(tmp_path: Path):
    args = runner.parse_args(
        [
            "--asset-root",
            str(tmp_path / "data"),
            "--archive",
            str(tmp_path / "data.tar"),
            "--source-root",
            str(tmp_path / "runs"),
            "--base-root",
            str(tmp_path / "base"),
            "--output-root",
            str(tmp_path / "output"),
            "--model-path",
            str(tmp_path / "model"),
            "--deployment-record",
            str(tmp_path / "DEPLOYMENT.json"),
        ]
    )

    assert args.batch_size == 16
    assert args.archive == tmp_path / "data.tar"


def test_public_path_aliases_are_sufficient_for_a_dry_run(tmp_path: Path):
    args = runner.parse_args(
        [
            "--runs-root",
            str(tmp_path / "runs"),
            "--model-root",
            str(tmp_path / "model"),
            "--mmlu-root",
            str(tmp_path / "mmlu"),
            "--output-root",
            str(tmp_path / "output"),
            "--dry-run",
        ]
    )

    assert args.source_root == tmp_path / "runs"
    assert args.model_path == tmp_path / "model"
    assert args.asset_root == tmp_path / "mmlu"
    assert args.dry_run is True


def test_dry_run_does_not_load_mmlu_assets_or_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    runs_root = tmp_path / "runs"
    runs_root.mkdir()
    checkpoints = tuple(
        MMLUCheckpoint(
            "olora_hard_only",
            seed,
            runs_root / f"seed-{seed}",
            runs_root / f"seed-{seed}" / "stages" / "stage_04" / "adapter",
        )
        for seed in runner.MMLU_BSR_SEEDS
    )
    monkeypatch.setattr(
        runner, "discover_hard_protection_mmlu_checkpoints", lambda _: checkpoints
    )
    monkeypatch.setattr(
        runner,
        "build_asset_manifest",
        lambda *_: pytest.fail("dry-run must not inspect MMLU assets"),
    )
    monkeypatch.setattr(
        runner,
        "load_mmlu_test_examples",
        lambda *_: pytest.fail("dry-run must not load the MMLU dataset"),
    )
    monkeypatch.setattr(
        runner,
        "load_qwen3_8b",
        lambda *_: pytest.fail("dry-run must not load the model"),
    )
    args = runner.parse_args(
        [
            "--runs-root",
            str(runs_root),
            "--model-root",
            str(tmp_path / "model"),
            "--mmlu-root",
            str(tmp_path / "mmlu"),
            "--output-root",
            str(tmp_path / "output"),
            "--dry-run",
        ]
    )

    assert runner.run(args) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["jobs"] == [
        "olora_hard_only-order_1-s42",
        "olora_hard_only-order_1-s2026",
        "olora_hard_only-order_1-s38",
    ]


def test_hard_contract_binds_assets_code_and_adapter_hashes(tmp_path: Path):
    adapter = tmp_path / "stage_04" / "adapter"
    adapter.mkdir(parents=True)
    weights = adapter / "adapter_model.safetensors"
    config = adapter / "adapter_config.json"
    weights.write_bytes(b"weights")
    config.write_bytes(b"config")
    checkpoint = MMLUCheckpoint("olora_hard_only", 42, tmp_path, adapter)
    builder = getattr(runner, "_contract", None)

    assert callable(builder)
    contract = builder(
        checkpoint,
        {"manifest_hash": "a" * 64},
        {"commit": "c", "tree": "t", "archive_sha256": "d"},
    )

    assert contract["namespace"] == runner.MMLU_HARD_NAMESPACE
    assert contract["asset_manifest_hash"] == "a" * 64
    assert contract["evaluation"] == "zero_shot_abcd_single_token_conditional_logprob"
    assert contract["temperature"] == 0.0
    assert contract["source"]["kind"] == "final_cl_adapter"
    assert contract["source"]["seed"] == 42
    assert (
        contract["source"]["checkpoint_sha256"]
        == hashlib.sha256(b"weights").hexdigest()
    )
    assert (
        contract["source"]["adapter_config_sha256"]
        == hashlib.sha256(b"config").hexdigest()
    )


def test_hard_base_contract_has_no_checkpoint_hash():
    builder = getattr(runner, "_contract", None)

    assert callable(builder)
    contract = builder(
        None,
        {"manifest_hash": "a" * 64},
        {"commit": "c", "tree": "t", "archive_sha256": "d"},
    )

    assert contract["source"] == {"kind": "base", "checkpoint_sha256": None}


def test_hard_asset_manifest_locks_the_official_test_content(
    tmp_path: Path, monkeypatch
):
    archive = tmp_path / "data.tar"
    archive.write_bytes(b"archive")
    test_root = tmp_path / "data" / "test"
    test_root.mkdir(parents=True)
    for subject in runner.MMLU_SUBJECTS:
        (test_root / f"{subject}_test.csv").write_text(
            "question,a,b,c,d,A\n", encoding="utf-8"
        )
    monkeypatch.setattr(runner, "EXPECTED_ARCHIVE_BYTES", len(b"archive"))
    monkeypatch.setattr(runner, "EXPECTED_TEST_ROWS", len(runner.MMLU_SUBJECTS))
    builder = getattr(runner, "build_asset_manifest", None)

    assert callable(builder)
    manifest = builder(tmp_path / "data", archive)

    assert manifest["archive_sha256"] == hashlib.sha256(b"archive").hexdigest()
    assert manifest["test_rows"] == len(runner.MMLU_SUBJECTS)
    assert manifest["few_shot_examples"] == 0
    assert len(manifest["manifest_hash"]) == 64


def test_base_score_requires_an_exact_completed_contract(tmp_path: Path):
    cell = tmp_path / "qwen3_8b_base-before_cl"
    cell.mkdir(parents=True)
    contract = {"protocol": "exact"}
    (cell / "manifest.json").write_text(
        json.dumps({"status": "complete", "contract": contract}), encoding="utf-8"
    )
    (cell / "metrics.json").write_text(
        json.dumps({"micro_accuracy": 0.7}), encoding="utf-8"
    )
    reader = getattr(runner, "_completed_score", None)

    assert callable(reader)
    assert reader(cell, contract) == 0.7
    assert reader(cell, {"protocol": "different"}) is None


def test_completed_hard_cell_resumes_without_loading_the_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cell = tmp_path / "completed"
    cell.mkdir()
    contract = {"protocol": "exact"}
    (cell / "manifest.json").write_text(
        json.dumps({"status": "complete", "contract": contract}), encoding="utf-8"
    )
    (cell / "metrics.json").write_text(
        json.dumps({"micro_accuracy": 0.625}), encoding="utf-8"
    )
    monkeypatch.setattr(
        runner,
        "load_qwen3_8b",
        lambda *_: pytest.fail("a completed cell must be resumed, not re-evaluated"),
    )

    score = runner._evaluate_cell(
        cell_id="olora_hard_only-order_1-s42",
        cell_root=cell,
        checkpoint=None,
        contract=contract,
        model_path=tmp_path / "model",
        examples=(),
        batch_size=16,
    )

    assert score == pytest.approx(0.625)
