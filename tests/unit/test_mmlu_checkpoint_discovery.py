import json
from pathlib import Path

import pytest

from sfor_cl.runtime.mmlu_experiments import (
    MMLU_METHODS,
    MMLU_SEEDS,
    discover_mmlu_checkpoints,
)


def _write_cell(root: Path, method: str, seed: int, suffix: str) -> None:
    cell = root / f"revision-main-s{seed}-{suffix}"
    adapter = cell / "stages" / "stage_04" / "adapter"
    adapter.mkdir(parents=True)
    (adapter / "adapter_model.safetensors").write_bytes(b"weights")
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


def test_discovery_requires_exact_4_by_3_final_checkpoints(tmp_path: Path):
    for method in MMLU_METHODS:
        for seed in MMLU_SEEDS:
            _write_cell(tmp_path, method, seed, f"{method}-{seed}")

    checkpoints = discover_mmlu_checkpoints(tmp_path)

    assert [(item.method, item.seed) for item in checkpoints] == [
        (method, seed) for method in MMLU_METHODS for seed in MMLU_SEEDS
    ]
    assert all(item.adapter_path.name == "adapter" for item in checkpoints)


def test_discovery_rejects_missing_seed(tmp_path: Path):
    for method in MMLU_METHODS:
        for seed in MMLU_SEEDS:
            if (method, seed) != ("sfor", 38):
                _write_cell(tmp_path, method, seed, f"{method}-{seed}")

    with pytest.raises(ValueError, match="missing final checkpoint"):
        discover_mmlu_checkpoints(tmp_path)
