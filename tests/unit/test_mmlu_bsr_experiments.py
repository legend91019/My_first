import json
from pathlib import Path

import pytest

from sfor_cl.runtime.mmlu_bsr_experiments import (
    MMLU_BSR_METHODS,
    MMLU_BSR_SEEDS,
    discover_bsr_mmlu_checkpoints,
    discover_hard_protection_mmlu_checkpoints,
)


def _write_cell(root: Path, method: str, seed: int) -> None:
    cell = root / f"revision-bod_bsr_v1-s{seed}-{method}"
    adapter = cell / "stages" / "stage_04" / "adapter"
    adapter.mkdir(parents=True)
    (adapter / "adapter_model.safetensors").write_bytes(b"weights")
    (adapter / "adapter_config.json").write_text("{}")
    status = "trained" if method == "olora_hard_only" else "complete"
    (cell / "manifest.json").write_text(json.dumps({"status": status}))
    (cell / "resolved_config.yaml").write_text(
        json.dumps(
            {
                "method": {"name": method},
                "model": {"alias": "qwen3_8b_base"},
                "seed": seed,
                "benchmark": {"order": "order_1"},
                "experiment": {
                    "variant": "qwen3_mmlu_hard_training_v1",
                    "stage_evaluation": False,
                },
            }
        )
    )


def test_discovery_requires_exact_two_bsr_methods_and_three_seeds(tmp_path: Path):
    for method in ("bod_olora", "bod_projected_lora"):
        for seed in MMLU_BSR_SEEDS:
            _write_cell(tmp_path, method, seed)

    checkpoints = discover_bsr_mmlu_checkpoints(tmp_path)

    assert [(item.method, item.seed) for item in checkpoints] == [
        (method, seed) for method in MMLU_BSR_METHODS for seed in MMLU_BSR_SEEDS
    ]


def test_discovery_rejects_four_b_checkpoint(tmp_path: Path):
    for method in ("bod_olora", "bod_projected_lora"):
        for seed in MMLU_BSR_SEEDS:
            _write_cell(tmp_path, method, seed)
    cell = tmp_path / "revision-bod_bsr_v1-s42-bod_olora"
    config = json.loads((cell / "resolved_config.yaml").read_text())
    config["model"]["alias"] = "qwen3_4b_base"
    (cell / "resolved_config.yaml").write_text(json.dumps(config))

    with pytest.raises(ValueError, match="missing final checkpoint"):
        discover_bsr_mmlu_checkpoints(tmp_path)


def test_hard_protection_discovery_requires_three_order1_cells(tmp_path: Path):
    for seed in MMLU_BSR_SEEDS:
        _write_cell(tmp_path, "olora_hard_only", seed)

    checkpoints = discover_hard_protection_mmlu_checkpoints(tmp_path)

    assert [(item.method, item.seed) for item in checkpoints] == [
        ("olora_hard_only", seed) for seed in MMLU_BSR_SEEDS
    ]


def test_hard_protection_discovery_rejects_legacy_component_cells(tmp_path: Path):
    for seed in MMLU_BSR_SEEDS:
        _write_cell(tmp_path, "olora_hard_only", seed)
    cell = tmp_path / "revision-bod_bsr_v1-s42-olora_hard_only"
    config = json.loads((cell / "resolved_config.yaml").read_text())
    config["experiment"]["variant"] = "olora_component_ablation_v1"
    (cell / "resolved_config.yaml").write_text(json.dumps(config))

    with pytest.raises(ValueError, match="missing final checkpoint"):
        discover_hard_protection_mmlu_checkpoints(tmp_path)


def test_hard_protection_discovery_requires_adapter_config(tmp_path: Path):
    for seed in MMLU_BSR_SEEDS:
        _write_cell(tmp_path, "olora_hard_only", seed)
    cell = tmp_path / "revision-bod_bsr_v1-s42-olora_hard_only"
    (cell / "stages" / "stage_04" / "adapter" / "adapter_config.json").unlink()

    with pytest.raises(ValueError, match="missing final checkpoint adapter"):
        discover_hard_protection_mmlu_checkpoints(tmp_path)
