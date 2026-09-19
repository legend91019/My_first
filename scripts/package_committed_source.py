import argparse
import hashlib
import io
import json
import re
import subprocess
import tarfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

FORBIDDEN_RELEASE_PARTS = frozenset(
    {
        "artifacts",
        "runs",
        "reports",
        "predictions",
        "checkpoints",
        "logs",
        "failed_runs",
        "weights",
    }
)
FORBIDDEN_SUFFIXES = frozenset(
    {".pt", ".bin", ".safetensors", ".ckpt", ".tar", ".gz", ".tgz", ".zip"}
)
CONTENT_SCAN_ALLOWLIST = (
    "docs/superpowers/plans/",
    "docs/superpowers/specs/",
    "tests/smoke/test_release_hygiene.py",
    "tests/unit/test_committed_deployment.py",
)
CONTENT_PATTERNS = (
    ("private key", re.compile(r"-----BEGIN(?: [A-Z]+)? PRIVATE KEY-----")),
    ("Hugging Face token", re.compile(r"(?<![A-Za-z0-9])hf_[A-Za-z0-9]{20,}")),
    (
        "private Windows absolute path",
        re.compile(r"(?i)(?<![A-Za-z0-9])[A-Za-z]:[\\/](?:Users|Desktop)[\\/]"),
    ),
    ("AutoDL private root", re.compile(r"/root/" + r"autodl-tmp(?:/|\b)")),
    ("private disk root", re.compile(r"/diskd/" + r"znsoft(?:/|\b)")),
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


def _forbidden_path_reason(path: str) -> str | None:
    parts = Path(path).parts
    forbidden_parts = sorted(set(parts) & FORBIDDEN_RELEASE_PARTS)
    if forbidden_parts:
        return f"forbidden result/runtime path component {forbidden_parts[0]!r}"
    if Path(path).suffix.lower() in FORBIDDEN_SUFFIXES:
        return f"forbidden binary/archive suffix {Path(path).suffix.lower()!r}"
    if (
        path.startswith("data/official_cl_benchmark_v1/")
        and path.endswith(".json")
    ):
        return "generated official benchmark JSON"
    return None


def _forbidden_content_reason(path: str, content: bytes) -> str | None:
    if any(path.startswith(prefix) for prefix in CONTENT_SCAN_ALLOWLIST):
        return None
    if b"\0" in content:
        return None
    text = content.decode("utf-8", errors="replace")
    for label, pattern in CONTENT_PATTERNS:
        if pattern.search(text):
            return label
    return None


def _validate_release_blob(path: str, content: bytes) -> None:
    reason = _forbidden_path_reason(path) or _forbidden_content_reason(path, content)
    if reason is not None:
        raise ValueError(f"forbidden tracked file {path}: {reason}")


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
        if object_type != "blob" or mode in {"120000", "160000"}:
            raise ValueError(f"unsupported tracked entry {mode} {object_type} {path}")
        content = _git(repo, "cat-file", "blob", object_id)
        _validate_release_blob(path, content)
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
