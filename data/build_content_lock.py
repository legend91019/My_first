import argparse
import json
from pathlib import Path

from sfor_cl.runtime.data_integrity import dataset_content_record
from sfor_cl.runtime.manifest import atomic_json


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build a content hash lock for already-prepared datasets"
    )
    parser.add_argument("names", nargs="*")
    parser.add_argument("--root", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    try:
        from datasets import load_from_disk
    except ImportError as exc:
        raise SystemExit("Install the project ML dependencies first") from exc
    source_lock = json.loads((args.root / "lock.json").read_text(encoding="utf-8"))
    names = tuple(args.names) or tuple(sorted(source_lock.get("assets", {})))
    if not names:
        raise SystemExit("data lock contains no prepared datasets")
    assets = {}
    for name in names:
        if name not in source_lock.get("assets", {}):
            raise SystemExit(f"dataset {name!r} is absent from data/lock.json")
        dataset_root = args.root / "prepared" / name
        assets[name] = {
            split: dataset_content_record(load_from_disk(dataset_root / split))
            for split in ("train", "test")
        }
    path = args.root / "content_lock.json"
    atomic_json(path, {"schema_version": 1, "assets": assets})
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
