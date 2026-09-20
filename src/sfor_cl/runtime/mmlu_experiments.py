"""Read-only discovery of Standard-CL checkpoints for MMLU evaluation."""

import json
from dataclasses import dataclass
from pathlib import Path

MMLU_METHODS: tuple[str, ...] = (
    "seq_lora",
    "olora",
    "projected_lora",
    "sfor",
)
MMLU_SEEDS: tuple[int, ...] = (42, 2026, 38)
MMLU_NAMESPACE = "mmlu_general_ability_v1"
_EXPECTED_PAIRS = frozenset(
    (method, seed) for method in MMLU_METHODS for seed in MMLU_SEEDS
)


@dataclass(frozen=True, slots=True)
class MMLUCheckpoint:
    """A final adapter produced by one completed 8B Order-1 CL cell."""

    method: str
    seed: int
    source_cell: Path
    adapter_path: Path


@dataclass(frozen=True, slots=True)
class MMLUJob:
    cell_id: str
    checkpoint: MMLUCheckpoint | None


def build_mmlu_jobs(checkpoints: tuple[MMLUCheckpoint, ...]) -> tuple[MMLUJob, ...]:
    expected = [(method, seed) for method in MMLU_METHODS for seed in MMLU_SEEDS]
    actual = [(item.method, item.seed) for item in checkpoints]
    if actual != expected:
        raise ValueError("MMLU checkpoints do not match the approved 4-by-3 grid")
    jobs = [MMLUJob("qwen3_8b_base-before_cl", None)]
    jobs.extend(
        MMLUJob(f"{item.method}-order_1-s{item.seed}", item) for item in checkpoints
    )
    return tuple(jobs)


def completed_result_matches(cell_root: Path, contract: dict[str, object]) -> bool:
    manifest_path = cell_root / "manifest.json"
    if not manifest_path.is_file() or not (cell_root / "metrics.json").is_file():
        return False
    try:
        manifest = _read_json(manifest_path)
    except ValueError:
        return False
    return manifest.get("status") == "complete" and manifest.get("contract") == contract


def read_deployment_identity(path: Path) -> dict[str, str]:
    record = _read_json(path)
    fields = ("commit", "tree", "archive_sha256")
    identity = {field: record.get(field) for field in fields}
    if not all(isinstance(value, str) and value for value in identity.values()):
        raise ValueError(f"incomplete MMLU deployment identity: {path}")
    return {field: str(identity[field]) for field in fields}


def discover_mmlu_checkpoints(source_root: Path) -> tuple[MMLUCheckpoint, ...]:
    """Return exactly the twelve approved final adapters under ``source_root``.

    The function has no side effects: it protects the source CL namespace from
    accidental writes and fails closed if the expected grid is incomplete or
    ambiguous.
    """

    if not source_root.is_dir():
        raise FileNotFoundError(f"MMLU source root does not exist: {source_root}")
    found: dict[tuple[str, int], MMLUCheckpoint] = {}
    for manifest_path in sorted(source_root.glob("*/manifest.json")):
        cell = manifest_path.parent
        manifest = _read_json(manifest_path)
        if manifest.get("status") != "complete":
            continue
        config = _read_json(cell / "resolved_config.yaml")
        method = _nested(config, "method", "name")
        model = _nested(config, "model", "alias")
        order = _nested(config, "benchmark", "order")
        seed = config.get("seed")
        if method not in MMLU_METHODS:
            continue
        if model != "qwen3_8b_base" or order != "order_1" or seed not in MMLU_SEEDS:
            continue
        adapter = cell / "stages" / "stage_04" / "adapter"
        if not (adapter / "adapter_model.safetensors").is_file():
            raise ValueError(f"missing final checkpoint adapter: {cell}")
        key = (str(method), int(seed))
        if key in found:
            raise ValueError(f"duplicate final checkpoint for {method}, seed {seed}")
        found[key] = MMLUCheckpoint(str(method), int(seed), cell, adapter)

    missing = _EXPECTED_PAIRS - found.keys()
    if missing:
        method, seed = sorted(missing)[0]
        raise ValueError(f"missing final checkpoint for {method}, seed {seed}")
    unexpected = found.keys() - _EXPECTED_PAIRS
    if unexpected:
        method, seed = sorted(unexpected)[0]
        raise ValueError(f"unexpected MMLU checkpoint for {method}, seed {seed}")
    return tuple(
        found[(method, seed)] for method in MMLU_METHODS for seed in MMLU_SEEDS
    )


def _read_json(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise ValueError(f"missing required cell metadata: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON metadata: {path}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"metadata must be a JSON object: {path}")
    return data


def _nested(config: dict[str, object], section: str, field: str) -> object:
    value = config.get(section)
    return value.get(field) if isinstance(value, dict) else None
