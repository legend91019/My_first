import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify prepared dataset metadata")
    parser.add_argument("name")
    parser.add_argument("--root", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    lock_path = args.root / "lock.json"
    if not lock_path.exists():
        raise SystemExit(
            f"missing {lock_path}; run python data/download.py {args.name}"
        )
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    try:
        record = lock["assets"][args.name]
    except KeyError as exc:
        raise SystemExit(f"dataset {args.name!r} is not locked") from exc
    destination = args.root / "prepared" / args.name
    missing = [name for name in ("train", "test") if not (destination / name).is_dir()]
    if missing:
        raise SystemExit(f"missing prepared splits: {missing}")
    print(f"verified {args.name}: {record['row_counts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
