from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import Any


class AssetVerificationError(RuntimeError):
    """Raised when a local asset differs from its immutable lock."""


@dataclass(frozen=True, slots=True)
class LockedFile:
    path: str
    size: int
    sha256: str


@dataclass(frozen=True, slots=True)
class SnapshotLock:
    schema_version: int
    alias: str
    repository: str
    revision: str
    files: tuple[LockedFile, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def build_snapshot_lock(
    root: Path, alias: str, repository: str, revision: str
) -> dict[str, Any]:
    files = tuple(
        LockedFile(
            path.relative_to(root).as_posix(), path.stat().st_size, file_sha256(path)
        )
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != "lock.json"
    )
    if not files:
        raise AssetVerificationError(f"snapshot {root} contains no files")
    return SnapshotLock(1, alias, repository, revision, files).to_dict()


def write_lock(path: Path, lock: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(lock, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def verify_snapshot_lock(root: Path, lock: dict[str, Any]) -> None:
    failures: list[str] = []
    for record in lock.get("files", []):
        path = root / record["path"]
        if not path.is_file():
            failures.append(f"missing {record['path']}")
            continue
        if path.stat().st_size != record["size"]:
            failures.append(f"size mismatch {record['path']}")
            continue
        if file_sha256(path) != record["sha256"]:
            failures.append(f"checksum mismatch {record['path']}")
    if failures:
        raise AssetVerificationError("; ".join(failures))


def redact_secret(text: str, secret: str | None) -> str:
    return text.replace(secret, "[REDACTED]") if secret else text

