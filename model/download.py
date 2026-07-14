import argparse
import json
import os
from pathlib import Path

from sfor_cl.runtime.assets import build_snapshot_lock, write_lock


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download and lock an official model snapshot"
    )
    parser.add_argument("alias")
    parser.add_argument("--revision")
    parser.add_argument("--root", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    manifest = json.loads((args.root / "manifest.yaml").read_text(encoding="utf-8"))
    try:
        repository = manifest["models"][args.alias]["repository"]
    except KeyError as exc:
        raise SystemExit(f"unknown model alias {args.alias!r}") from exc
    try:
        from huggingface_hub import HfApi, snapshot_download
    except ImportError as exc:
        raise SystemExit("Install this project before downloading models") from exc
    token = os.environ.get("HF_TOKEN")
    revision = args.revision or HfApi(token=token).repo_info(repository).sha
    destination = args.root / "weights" / args.alias
    snapshot_download(
        repository,
        revision=revision,
        local_dir=destination,
        token=token,
        resume_download=True,
    )
    lock_path = args.root / "lock.json"
    lock_file = (
        json.loads(lock_path.read_text(encoding="utf-8"))
        if lock_path.exists()
        else {"schema_version": 1, "assets": {}}
    )
    lock_file["assets"][args.alias] = build_snapshot_lock(
        destination, args.alias, repository, revision
    )
    write_lock(lock_path, lock_file)
    print(f"locked {args.alias} at revision {revision}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
