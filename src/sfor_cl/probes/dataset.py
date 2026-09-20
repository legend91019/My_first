import json
import random
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from hashlib import sha256
from typing import Any


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def select_stratified_probe(
    rows: Sequence[dict[str, Any]],
    labels: tuple[str, ...],
    *,
    size: int,
    seed: int,
) -> tuple[int, ...]:
    if not labels or len(set(labels)) != len(labels):
        raise ValueError("probe labels must be non-empty and unique")
    if size < len(labels):
        raise ValueError("probe size must provide at least one row per label")
    if size > len(rows):
        raise ValueError("probe size exceeds the available rows")

    buckets: dict[str, list[int]] = {label: [] for label in labels}
    for index, row in enumerate(rows):
        label = row.get("label")
        if label not in buckets:
            raise ValueError(f"unknown label {label!r} at source row {index}")
        buckets[str(label)].append(index)
    missing = [label for label, indices in buckets.items() if not indices]
    if missing:
        raise ValueError(f"probe source has no rows for labels: {missing}")

    quotas = {label: 1 for label in labels}
    remaining = size - len(labels)
    while remaining:
        allocated = False
        for label in labels:
            if quotas[label] >= len(buckets[label]):
                continue
            quotas[label] += 1
            remaining -= 1
            allocated = True
            if remaining == 0:
                break
        if not allocated:
            raise ValueError("probe size exceeds the available stratified rows")

    rng = random.Random(seed)
    selected: list[int] = []
    for label in labels:
        selected.extend(rng.sample(buckets[label], quotas[label]))
    return tuple(sorted(selected))


@dataclass(frozen=True, slots=True)
class ProbeAssetManifest:
    schema_version: int
    task: str
    split: str
    size: int
    seed: int
    labels: tuple[str, ...]
    source_indices: tuple[int, ...]
    selected_labels: tuple[str, ...]
    content_sha256: str
    serialized_prompt_sha256: str
    asset_hash: str
    manifest_hash: str

    @classmethod
    def build(
        cls,
        *,
        task: str,
        split: str,
        rows: Sequence[dict[str, Any]],
        source_indices: Sequence[int],
        labels: tuple[str, ...],
        serialized_prompts: Sequence[str],
        seed: int,
        asset_hash: str,
    ) -> "ProbeAssetManifest":
        indices = tuple(int(index) for index in source_indices)
        if len(rows) != len(indices) or len(rows) != len(serialized_prompts):
            raise ValueError("probe rows, indices, and prompts must have equal lengths")
        if tuple(sorted(set(indices))) != indices:
            raise ValueError("probe source indices must be sorted and unique")
        selected_labels = tuple(str(row.get("label")) for row in rows)
        if any(label not in labels for label in selected_labels):
            raise ValueError("probe rows contain a label outside the frozen vocabulary")
        content_sha256 = sha256(_canonical_bytes(list(rows))).hexdigest()
        serialized_prompt_sha256 = sha256(
            json.dumps(
                list(serialized_prompts),
                separators=(",", ":"),
                ensure_ascii=False,
            ).encode("utf-8")
        ).hexdigest()
        payload = {
            "schema_version": 1,
            "task": task,
            "split": split,
            "size": len(rows),
            "seed": int(seed),
            "labels": list(labels),
            "source_indices": list(indices),
            "selected_labels": list(selected_labels),
            "content_sha256": content_sha256,
            "serialized_prompt_sha256": serialized_prompt_sha256,
            "asset_hash": asset_hash,
        }
        return cls(
            schema_version=1,
            task=task,
            split=split,
            size=len(rows),
            seed=int(seed),
            labels=tuple(labels),
            source_indices=indices,
            selected_labels=selected_labels,
            content_sha256=content_sha256,
            serialized_prompt_sha256=serialized_prompt_sha256,
            asset_hash=asset_hash,
            manifest_hash=sha256(_canonical_bytes(payload)).hexdigest(),
        )

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ProbeAssetManifest":
        payload = dict(value)
        expected = str(payload.pop("manifest_hash", ""))
        actual = sha256(_canonical_bytes(payload)).hexdigest()
        if not expected or expected != actual:
            raise ValueError("probe manifest hash mismatch")
        converted = dict(payload)
        converted["labels"] = tuple(payload["labels"])
        converted["source_indices"] = tuple(payload["source_indices"])
        converted["selected_labels"] = tuple(payload["selected_labels"])
        return cls(**converted, manifest_hash=expected)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
