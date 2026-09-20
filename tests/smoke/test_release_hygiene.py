import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "package_committed_source.py"


def test_current_committed_tree_packages_as_source_only(tmp_path: Path) -> None:
    archive = tmp_path / "source.tar"
    metadata = tmp_path / "source.json"
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--repo",
            str(ROOT),
            "--commit",
            "HEAD",
            "--archive",
            str(archive),
            "--metadata",
            str(metadata),
            "--timestamp",
            "2026-09-20T00:00:00Z",
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    paths = {
        item["path"]
        for item in json.loads(metadata.read_text(encoding="utf-8"))["tracked_files"]
    }
    assert "data/manifest.yaml" in paths
    assert "model/manifest.yaml" in paths
    assert not any(
        part in {"artifacts", "runs", "reports", "predictions", "checkpoints", "logs"}
        for path in paths
        for part in Path(path).parts
    )
    assert not any(
        path.startswith("data/official_cl_benchmark_v1/") and path.endswith(".json")
        for path in paths
    )
