"""Read-only discovery for the Qwen3-8B BSR MMLU extension."""

import json
from pathlib import Path

from sfor_cl.runtime.mmlu_experiments import MMLUCheckpoint, MMLU_SEEDS


MMLU_BSR_METHODS: tuple[str, ...] = ("olora_bsr", "projected_lora_bsr")
MMLU_BSR_SEEDS: tuple[int, ...] = MMLU_SEEDS
MMLU_BSR_NAMESPACE = "mmlu_general_ability_bsr_v1"
_SOURCE_METHODS = {
    "bod_olora": "olora_bsr",
    "bod_projected_lora": "projected_lora_bsr",
}
_EXPECTED_PAIRS = frozenset(
    (method, seed) for method in MMLU_BSR_METHODS for seed in MMLU_BSR_SEEDS
)


def discover_bsr_mmlu_checkpoints(source_root: Path) -> tuple[MMLUCheckpoint, ...]:
    """Return exactly six final Qwen3-8B Order-1 BSR adapters."""

    if not source_root.is_dir():
        raise FileNotFoundError(f"MMLU BSR source root does not exist: {source_root}")
    found: dict[tuple[str, int], MMLUCheckpoint] = {}
    for manifest_path in sorted(source_root.glob("*/manifest.json")):
        cell = manifest_path.parent
        try:
            manifest = _read_json(manifest_path)
            config = _read_json(cell / "resolved_config.yaml")
        except ValueError:
            continue
        if manifest.get("status") != "complete":
            continue
        source_method = _nested(config, "method", "name")
        method = _SOURCE_METHODS.get(str(source_method))
        model = _nested(config, "model", "alias")
        order = _nested(config, "benchmark", "order")
        seed = config.get("seed")
        if method is None:
            continue
        if model != "qwen3_8b_base" or order != "order_1" or seed not in MMLU_BSR_SEEDS:
            continue
        adapter = cell / "stages" / "stage_04" / "adapter"
        if not (adapter / "adapter_model.safetensors").is_file():
            raise ValueError(f"missing final checkpoint adapter: {cell}")
        key = (method, int(seed))
        if key in found:
            raise ValueError(f"duplicate final checkpoint for {method}, seed {seed}")
        found[key] = MMLUCheckpoint(method, int(seed), cell, adapter)
    missing = _EXPECTED_PAIRS - found.keys()
    if missing:
        method, seed = sorted(missing)[0]
        raise ValueError(f"missing final checkpoint for {method}, seed {seed}")
    return tuple(found[(method, seed)] for method in MMLU_BSR_METHODS for seed in MMLU_BSR_SEEDS)


def _read_json(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise ValueError(f"missing required cell metadata: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON metadata: {path}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"metadata must be a JSON object: {path}")
    return value


def _nested(config: dict[str, object], section: str, field: str) -> object:
    value = config.get(section)
    return value.get(field) if isinstance(value, dict) else None
