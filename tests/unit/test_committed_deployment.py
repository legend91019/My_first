import hashlib
import json
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).parents[2]
SCRIPT = ROOT / "scripts/package_committed_source.py"


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _fixture_repository(root: Path) -> tuple[Path, str]:
    repo = root / "repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.email", "codex@example.invalid")
    _git(repo, "config", "user.name", "Codex Test")
    (repo / "src").mkdir()
    (repo / "src/app.py").write_text("print('committed')\n", encoding="utf-8")
    (repo / "README.md").write_text("tracked\n", encoding="utf-8")
    (repo / "data").mkdir()
    (repo / "data/manifest.yaml").write_text("tracked-data\n", encoding="utf-8")
    (repo / "model").mkdir()
    (repo / "model/manifest.yaml").write_text("tracked-model\n", encoding="utf-8")
    _git(
        repo,
        "add",
        "src/app.py",
        "README.md",
        "data/manifest.yaml",
        "model/manifest.yaml",
    )
    _git(repo, "commit", "-m", "fixture")
    commit = _git(repo, "rev-parse", "HEAD")
    (repo / "src/app.py").write_text("print('dirty')\n", encoding="utf-8")
    for directory in ("data", "model", "runs", "logs", "failed_runs"):
        path = repo / directory
        path.mkdir(exist_ok=True)
        (path / "preserve.txt").write_text(directory, encoding="utf-8")
    return repo, commit


def _package(
    repo: Path, commit: str, archive: Path, metadata: Path
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--repo",
            str(repo),
            "--commit",
            commit,
            "--archive",
            str(archive),
            "--metadata",
            str(metadata),
            "--timestamp",
            "2026-08-03T00:00:00Z",
        ],
        capture_output=True,
        text=True,
        check=False,
    )


def test_package_uses_exact_committed_blobs_and_excludes_runtime_assets(
    tmp_path: Path,
) -> None:
    repo, commit = _fixture_repository(tmp_path)
    archive = tmp_path / "source.tar"
    metadata_path = tmp_path / "DEPLOYMENT.json"

    result = _package(repo, commit, archive, metadata_path)

    assert result.returncode == 0, result.stderr
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["commit_sha"] == commit
    assert metadata["tree_sha"] == _git(repo, "rev-parse", f"{commit}^{{tree}}")
    assert metadata["archive_sha256"] == hashlib.sha256(
        archive.read_bytes()
    ).hexdigest()
    assert metadata["deployment_timestamp"] == "2026-08-03T00:00:00Z"
    assert [entry["path"] for entry in metadata["tracked_files"]] == [
        "README.md",
        "src/app.py",
    ]
    with tarfile.open(archive, "r") as stream:
        names = stream.getnames()
        source = stream.extractfile("src/app.py")
        assert source is not None
        assert source.read() == b"print('committed')\n"
    assert names == ["README.md", "src/app.py"]
    assert not any(
        name.split("/", 1)[0] in {"data", "model", "runs", "logs", "failed_runs"}
        for name in names
    )


def test_package_is_deterministic_for_one_commit(tmp_path: Path) -> None:
    repo, commit = _fixture_repository(tmp_path)
    first = tmp_path / "first.tar"
    second = tmp_path / "second.tar"

    first_result = _package(repo, commit, first, tmp_path / "first.json")
    second_result = _package(repo, commit, second, tmp_path / "second.json")

    assert first_result.returncode == 0, first_result.stderr
    assert second_result.returncode == 0, second_result.stderr
    assert first.read_bytes() == second.read_bytes()
