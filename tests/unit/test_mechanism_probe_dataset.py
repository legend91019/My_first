import copy
import hashlib
import json

import pytest

from sfor_cl.probes.dataset import ProbeAssetManifest, select_stratified_probe


def _rows(per_label: int = 40) -> list[dict[str, str]]:
    return [
        {"sentence": f"{label}-{index}", "label": label}
        for label in ("A", "B", "C")
        for index in range(per_label)
    ]


def test_stratified_probe_is_unique_deterministic_and_covers_every_class() -> None:
    rows = _rows()
    before = copy.deepcopy(rows)

    first = select_stratified_probe(rows, ("A", "B", "C"), size=51, seed=1729)
    second = select_stratified_probe(rows, ("A", "B", "C"), size=51, seed=1729)

    assert first == second
    assert len(first) == len(set(first)) == 51
    assert tuple(sorted(first)) == first
    assert {rows[index]["label"] for index in first} == {"A", "B", "C"}
    assert rows == before


def test_stratified_probe_rejects_unknown_labels_and_impossible_sizes() -> None:
    with pytest.raises(ValueError, match="unknown label"):
        select_stratified_probe(
            [{"sentence": "x", "label": "other"}], ("A",), size=1, seed=1
        )
    with pytest.raises(ValueError, match="at least one row per label"):
        select_stratified_probe(_rows(), ("A", "B", "C"), size=2, seed=1)
    with pytest.raises(ValueError, match="exceeds"):
        select_stratified_probe(_rows(1), ("A", "B", "C"), size=4, seed=1)


def test_probe_manifest_hashes_indices_rows_prompts_and_source_asset() -> None:
    rows = _rows()
    indices = select_stratified_probe(rows, ("A", "B", "C"), size=12, seed=17)
    selected = [rows[index] for index in indices]
    prompts = [f"Prompt:{row['sentence']}" for row in selected]

    manifest = ProbeAssetManifest.build(
        task="dbpedia",
        split="test",
        rows=selected,
        source_indices=indices,
        labels=("A", "B", "C"),
        serialized_prompts=prompts,
        seed=17,
        asset_hash="asset-123",
    )

    canonical_rows = json.dumps(
        selected, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    canonical_prompts = json.dumps(
        prompts, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    assert manifest.size == 12
    assert manifest.source_indices == indices
    assert manifest.selected_labels == tuple(row["label"] for row in selected)
    assert manifest.content_sha256 == hashlib.sha256(canonical_rows).hexdigest()
    assert (
        manifest.serialized_prompt_sha256
        == hashlib.sha256(canonical_prompts).hexdigest()
    )
    assert manifest.asset_hash == "asset-123"
    assert (
        manifest.manifest_hash
        == ProbeAssetManifest.from_dict(manifest.to_dict()).manifest_hash
    )

    changed = list(prompts)
    changed[0] += " changed"
    changed_manifest = ProbeAssetManifest.build(
        task="dbpedia",
        split="test",
        rows=selected,
        source_indices=indices,
        labels=("A", "B", "C"),
        serialized_prompts=changed,
        seed=17,
        asset_hash="asset-123",
    )
    assert (
        changed_manifest.serialized_prompt_sha256 != manifest.serialized_prompt_sha256
    )
    assert changed_manifest.manifest_hash != manifest.manifest_hash
