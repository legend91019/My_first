from pathlib import Path

from sfor_cl.runtime.assets import file_sha256


def tree_checksums(root: Path, exclude: frozenset[str] = frozenset()) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): file_sha256(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name not in exclude
    }
