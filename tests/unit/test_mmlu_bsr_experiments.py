import json
from pathlib import Path

import pytest

from sfor_cl.runtime.mmlu_bsr_experiments import (
    MMLU_BSR_METHODS,
    MMLU_BSR_SEEDS,
    discover_bsr_mmlu_checkpoints,
)


def _write_cell(root: Path, method: str, seed: int) -> None:
    cell = root / f"revision-bod_bsr_v1-s{seed}-{method}"
    adapter = cell / "stages" / "stage_04" / "adapter"
    adapter.mkdir(parents=True)
    (adapter / "adapter_model.safetensors").write_bytes(b"weights")
    (adapter / "adapter_config.json").write_text("{}")
    (cell / "manifest.json").write_text(json.dumps({"status": "complete"}))
    (cell / "resolved_config.yaml").write_text(
        json.dumps(
            {
                "method": {"name": method},
                "model": {"alias": "qwen3_8b_base"},
                "seed": seed,
                "benchmark": {"order": "order_1"},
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
