"""Read-only access to the O-LoRA CL_Benchmark asset.

The legacy prepared-data loader remains unchanged.  This module deliberately
reads the copied official JSON files directly so their source hashes and row
ordering can be checked before a run starts.
"""

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any, cast

OFFICIAL_BENCHMARK_V1 = "official_cl_benchmark_v1"
OFFICIAL_BENCHMARK_V2 = "official_cl_benchmark_v2"
OFFICIAL_BENCHMARK_V3 = "official_cl_benchmark_v3"
OFFICIAL_BENCHMARK = OFFICIAL_BENCHMARK_V3
OFFICIAL_BENCHMARKS = frozenset(
    {OFFICIAL_BENCHMARK_V1, OFFICIAL_BENCHMARK_V2, OFFICIAL_BENCHMARK_V3}
)
OFFICIAL_ASSET_BENCHMARK = OFFICIAL_BENCHMARK_V1
OFFICIAL_DATA_ROOT = Path("data") / OFFICIAL_ASSET_BENCHMARK
OFFICIAL_SOURCE_COMMIT = "07117e1fc4a5f5ad9308a815a42cee8f46502dc8"
OFFICIAL_SPLITS = ("train", "test", "dev")
OFFICIAL_PROMPT_QWEN_ENHANCED = "qwen_enhanced_v1"
OFFICIAL_PROMPT_OLORA_LITERAL = "olora_literal_v1"


@dataclass(frozen=True, slots=True)
class OfficialTaskSpec:
    name: str
    category: str
    labels: tuple[str, ...]
    source_subdir: str


OFFICIAL_TASK_SPECS: dict[str, OfficialTaskSpec] = {
    "dbpedia": OfficialTaskSpec(
        "dbpedia",
        "TC",
        (
            "Company",
            "Educational Institution",
            "Artist",
            "Athlete",
            "Office Holder",
            "Mean of Transportation",
            "Building",
            "Natural Place",
            "Village",
            "Animal",
            "Plant",
            "Album",
            "Film",
            "Written Work",
        ),
        "TC/dbpedia",
    ),
    "amazon": OfficialTaskSpec(
        "amazon",
        "SC",
        ("very negative", "negative", "neutral", "positive", "very positive"),
        "SC/amazon",
    ),
    "yahoo": OfficialTaskSpec(
        "yahoo",
        "TC",
        (
            "Society & Culture",
            "Science & Mathematics",
            "Health",
            "Education & Reference",
            "Computers & Internet",
            "Sports",
            "Business & Finance",
            "Entertainment & Music",
            "Family & Relationships",
            "Politics & Government",
        ),
        "TC/yahoo",
    ),
    "agnews": OfficialTaskSpec(
        "agnews",
        "TC",
        ("World", "Sports", "Business", "Science or Technology"),
        "TC/agnews",
    ),
}


def official_task_spec(task: str) -> OfficialTaskSpec:
    try:
        return OFFICIAL_TASK_SPECS[task]
    except KeyError as exc:
        raise ValueError(f"unknown official task: {task}") from exc


def load_official_rows(
    root: Path, task: str, split: str, limit: int | None = None
) -> list[dict[str, Any]]:
    """Load and validate an official JSON split without changing row order."""

    if split not in {"train", "test", "dev"}:
        raise ValueError(f"unsupported official split: {split}")
    spec = official_task_spec(task)
    labels_path = root / task / "labels.json"
    split_path = root / task / f"{split}.json"
    if not labels_path.is_file() or not split_path.is_file():
        raise FileNotFoundError(f"missing official asset for {task}/{split}")
    labels = tuple(json.loads(labels_path.read_text(encoding="utf-8")))
    if labels != spec.labels:
        raise ValueError(f"official labels differ from frozen schema for {task}")
    rows = json.loads(split_path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError(f"official split is not a JSON list: {split_path}")
    selected = rows if limit is None else rows[:limit]
    if limit is not None and (limit < 0 or len(selected) != limit):
        raise ValueError(
            f"official {task}/{split} has {len(rows)} rows, cannot provide {limit}"
        )
    result: list[dict[str, Any]] = []
    for index, row in enumerate(selected):
        if not isinstance(row, dict) or not isinstance(row.get("sentence"), str):
            raise ValueError(f"invalid official row {task}/{split}/{index}")
        label = row.get("label")
        if label not in labels:
            raise ValueError(f"unknown label {label!r} in {task}/{split}/{index}")
        result.append(dict(row))
    return result


def _canonical_payload(payload: dict[str, Any]) -> bytes:
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def official_manifest_hash(manifest: dict[str, Any]) -> str:
    payload = {key: value for key, value in manifest.items() if key != "asset_hash"}
    return sha256(_canonical_payload(payload)).hexdigest()


def verify_official_asset(root: Path = OFFICIAL_DATA_ROOT) -> dict[str, Any]:
    """Verify manifest identity, file hashes, row counts, and label schemas."""

    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"missing official asset manifest: {manifest_path}")
    manifest = cast(
        dict[str, Any], json.loads(manifest_path.read_text(encoding="utf-8"))
    )
    if manifest.get("benchmark") != OFFICIAL_ASSET_BENCHMARK:
        raise ValueError("official asset manifest benchmark name mismatch")
    if manifest.get("source_commit") != OFFICIAL_SOURCE_COMMIT:
        raise ValueError("official asset source commit mismatch")
    if manifest.get("asset_hash") != official_manifest_hash(manifest):
        raise ValueError("official asset manifest hash mismatch")
    task_records = manifest.get("tasks")
    if not isinstance(task_records, dict) or set(task_records) != set(
        OFFICIAL_TASK_SPECS
    ):
        raise ValueError("official asset manifest task set mismatch")
    for task, record in task_records.items():
        spec = official_task_spec(task)
        if tuple(record.get("labels", ())) != spec.labels:
            raise ValueError(f"official asset label manifest mismatch for {task}")
        labels_record = record.get("labels_file")
        if not isinstance(labels_record, dict):
            raise ValueError(f"official labels file record missing for {task}")
        labels_path = root / labels_record["path"]
        if not labels_path.is_file():
            raise FileNotFoundError(f"missing official labels file: {labels_path}")
        labels_digest = sha256(labels_path.read_bytes()).hexdigest()
        if labels_digest != labels_record.get("sha256"):
            raise ValueError(f"official labels checksum mismatch: {labels_path}")
        for split in OFFICIAL_SPLITS:
            file_record = record[split]
            path = root / file_record["path"]
            if not path.is_file():
                raise FileNotFoundError(f"missing official asset file: {path}")
            digest = sha256(path.read_bytes()).hexdigest()
            if digest != file_record["sha256"]:
                raise ValueError(f"official asset checksum mismatch: {path}")
            if digest != file_record.get("source_sha256"):
                raise ValueError(f"official source checksum mismatch: {path}")
            full_rows = load_official_rows(root, task, split)
            if len(full_rows) != file_record["source_row_count"]:
                raise ValueError(f"official source row count mismatch: {path}")
            rows = load_official_rows(root, task, split, file_record["limit"])
            if len(rows) != file_record["row_count"]:
                raise ValueError(f"official asset row count mismatch: {path}")
    return manifest
