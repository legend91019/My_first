import argparse
import hashlib
import io
import json
import subprocess
import tarfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PRESERVED_RUNTIME_ROOTS = frozenset(
    {"data", "model", "runs", "logs", "failed_runs"}
)


def _git(repo: Path, *args: str) -> bytes:
    result = subprocess.run(
        ["git", *args],
        cwd=repo,
        check=False,
        capture_output=True,
    )
    if result.returncode != 0:
        message = result.stderr.decode("utf-8", errors="replace").strip()
        raise ValueError(f"git {' '.join(args)} failed: {message}")
    return result.stdout


def _git_text(repo: Path, *args: str) -> str:
    return _git(repo, *args).decode("ascii").strip()


def _committed_files(
    repo: Path, commit: str
) -> tuple[str, str, tuple[dict[str, Any], ...]]:
    commit_sha = _git_text(repo, "rev-parse", "--verify", f"{commit}^{{commit}}")
    tree_sha = _git_text(repo, "rev-parse", f"{commit_sha}^{{tree}}")
    raw = _git(repo, "ls-tree", "-r", "-z", "--full-tree", commit_sha)
    files: list[dict[str, Any]] = []
    for record in raw.split(b"\0"):
        if not record:
            continue
        header, raw_path = record.split(b"\t", 1)
        mode, object_type, object_id = header.decode("ascii").split(" ")
        path = raw_path.decode("utf-8")
        if path.split("/", 1)[0] in PRESERVED_RUNTIME_ROOTS:
            continue
        if object_type != "blob" or mode in {"120000", "160000"}:
            raise ValueError(f"unsupported tracked entry {mode} {object_type} {path}")
        content = _git(repo, "cat-file", "blob", object_id)
        files.append(
            {
                "path": path,
                "mode": 0o755 if mode == "100755" else 0o644,
                "git_blob": object_id,
                "size": len(content),
                "sha256": hashlib.sha256(content).hexdigest(),
                "content": content,
            }
        )
    files.sort(key=lambda item: item["path"])
    return commit_sha, tree_sha, tuple(files)


def package_committed_source(
    repo: Path,
    commit: str,
    archive_path: Path,
    metadata_path: Path,
    *,
    timestamp: str,
) -> dict[str, Any]:
    commit_sha, tree_sha, files = _committed_files(repo.resolve(), commit)
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_archive = archive_path.with_suffix(archive_path.suffix + ".tmp")
    with tarfile.open(temporary_archive, "w", format=tarfile.GNU_FORMAT) as stream:
        for record in files:
            info = tarfile.TarInfo(str(record["path"]))
            info.size = int(record["size"])
            info.mode = int(record["mode"])
            info.mtime = 0
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            stream.addfile(info, io.BytesIO(record["content"]))
    temporary_archive.replace(archive_path)
    tracked_files = [
        {
            "path": record["path"],
            "git_blob": record["git_blob"],
            "sha256": record["sha256"],
            "size": record["size"],
        }
        for record in files
    ]
    manifest_hash = hashlib.sha256(
        json.dumps(
            tracked_files, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()
    metadata = {
        "schema_version": 1,
        "commit_sha": commit_sha,
        "tree_sha": tree_sha,
        "archive_sha256": hashlib.sha256(archive_path.read_bytes()).hexdigest(),
        "archive_name": archive_path.name,
        "deployment_timestamp": timestamp,
        "tracked_file_manifest_sha256": manifest_hash,
        "tracked_files": tracked_files,
    }
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_metadata = metadata_path.with_suffix(metadata_path.suffix + ".tmp")
    temporary_metadata.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary_metadata.replace(metadata_path)
    return metadata


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Package an exact committed Git tree for remote deployment."
    )
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--commit", default="HEAD")
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument(
        "--timestamp",
        default=datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z"),
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    metadata = package_committed_source(
        args.repo,
        args.commit,
        args.archive,
        args.metadata,
        timestamp=args.timestamp,
    )
    print(
        json.dumps(
            {
                "commit_sha": metadata["commit_sha"],
                "tree_sha": metadata["tree_sha"],
                "archive_sha256": metadata["archive_sha256"],
                "tracked_file_count": len(metadata["tracked_files"]),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
