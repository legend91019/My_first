import json
from pathlib import Path
from typing import Any


def load_runs(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for manifest_path in sorted(root.glob("*/manifest.json")):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("status") != "complete":
            continue
        run_root = manifest_path.parent
        config = json.loads(
            (run_root / "resolved_config.yaml").read_text(encoding="utf-8")
        )
        summary_path = run_root / "metrics" / "summary.json"
        if not summary_path.exists():
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        rows.append({"run_id": run_root.name, **config, **summary})
    return rows


def load_probe_rows(root: Path) -> list[dict[str, Any]]:
    try:
        import pandas as pd
    except ImportError as exc:
        raise RuntimeError(
            "pandas and PyArrow are required to load probe data"
        ) from exc
    rows: list[dict[str, Any]] = []
    for path in sorted(root.glob("*/probes/steps.parquet")):
        frame = pd.read_parquet(path)
        frame["run_id"] = path.parents[1].name
        rows.extend(frame.to_dict(orient="records"))
    return rows
