import argparse
import json
from pathlib import Path

from sfor_cl.runtime.assets import (
    AssetVerificationError,
    verify_model_metadata,
    verify_snapshot_lock,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify a locked model snapshot")
    parser.add_argument("alias")
    parser.add_argument("--root", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    lock_path = args.root / "lock.json"
    if not lock_path.exists():
        raise SystemExit(
            f"missing {lock_path}; run python model/download.py {args.alias}"
        )
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    manifest = json.loads((args.root / "manifest.yaml").read_text(encoding="utf-8"))
    try:
        record = lock["assets"][args.alias]
        specification = manifest["models"][args.alias]
        snapshot = args.root / "weights" / args.alias
        verify_snapshot_lock(snapshot, record)
        verify_model_metadata(snapshot, specification)
    except (KeyError, AssetVerificationError) as exc:
        raise SystemExit(str(exc)) from exc
    print(f"verified {args.alias} at {record['revision']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
