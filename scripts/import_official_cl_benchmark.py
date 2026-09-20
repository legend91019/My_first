"""Copy and lock the official O-LoRA CL_Benchmark into a new asset namespace."""

import argparse
import json
import shutil
import subprocess
from hashlib import sha256
from pathlib import Path
from typing import Any

from sfor_cl.data.official import (
    OFFICIAL_ASSET_BENCHMARK,
    OFFICIAL_SOURCE_COMMIT,
    OFFICIAL_SPLITS,
    OFFICIAL_TASK_SPECS,
    official_manifest_hash,
)

LIMITS = {
    "dbpedia": (10_000, 200),
    "amazon": (5_000, 200),
    "yahoo": (10_000, 200),
    "agnews": (4_000, 200),
}


def _sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _source_commit(source: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(f"source is not a git checkout: {source}") from exc


def build_asset(source: Path, destination: Path) -> dict[str, Any]:
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty asset: {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    source_commit = _source_commit(source)
    if source_commit != OFFICIAL_SOURCE_COMMIT:
        raise ValueError(
            f"source commit {source_commit} does not match frozen official commit "
            f"{OFFICIAL_SOURCE_COMMIT}"
        )
    records: dict[str, Any] = {}
    for task, spec in OFFICIAL_TASK_SPECS.items():
        source_dir = source / "CL_Benchmark" / spec.source_subdir
        target_dir = destination / task
        target_dir.mkdir()
        labels_path = source_dir / "labels.json"
        labels = json.loads(labels_path.read_text(encoding="utf-8"))
        if tuple(labels) != spec.labels:
            raise ValueError(f"source labels do not match frozen schema for {task}")
        shutil.copy2(labels_path, target_dir / "labels.json")
        task_record: dict[str, Any] = {"labels": list(spec.labels)}
        train_limit, test_limit = LIMITS[task]
        for split, limit in zip(
            OFFICIAL_SPLITS, (train_limit, test_limit, test_limit), strict=True
        ):
            source_path = source_dir / f"{split}.json"
            rows = json.loads(source_path.read_text(encoding="utf-8"))
            if not isinstance(rows, list) or len(rows) < limit:
                raise ValueError(f"source {task}/{split} has fewer than {limit} rows")
            if any(row.get("label") not in spec.labels for row in rows[:limit]):
                raise ValueError(f"source {task}/{split} contains an unknown label")
            target_path = target_dir / f"{split}.json"
            shutil.copy2(source_path, target_path)
            task_record[split] = {
                "path": f"{task}/{split}.json",
                "size": target_path.stat().st_size,
                "sha256": _sha256(target_path),
                "source_path": str(source_path.relative_to(source)),
                "source_sha256": _sha256(source_path),
                "source_row_count": len(rows),
                "limit": limit,
                "row_count": limit,
            }
        task_record["labels_file"] = {
            "path": f"{task}/labels.json",
            "size": (target_dir / "labels.json").stat().st_size,
            "sha256": _sha256(target_dir / "labels.json"),
        }
        records[task] = task_record
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "benchmark": OFFICIAL_ASSET_BENCHMARK,
        "source_repository": "O-LoRA",
        "source_commit": source_commit,
        "tasks": records,
    }
    manifest["asset_hash"] = official_manifest_hash(manifest)
    (destination / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (destination / "README.md").write_text(
        "# Official CL_Benchmark asset\n\n"
        "Copied read-only from the O-LoRA repository. Verify with "
        "`python scripts/verify_official_cl_benchmark.py`.\n",
        encoding="utf-8",
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument(
        "--destination", type=Path, default=Path("data/official_cl_benchmark_v1")
    )
    args = parser.parse_args()
    manifest = build_asset(args.source, args.destination)
    print(
        json.dumps(
            {
                "asset_hash": manifest["asset_hash"],
                "destination": str(args.destination),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
