import json
from pathlib import Path
from typing import Any


def _config_axes(config: dict[str, Any]) -> dict[str, Any]:
    method = config["method"]
    benchmark = config["benchmark"]
    experiment = config["experiment"]
    variant = experiment.get("variant", "default")
    return {
        "experiment": experiment.get("name", ""),
        "seed": config["seed"],
        "model": config["model"]["alias"],
        "method": method["name"],
        "rank": method["rank"],
        "k_layer": (
            int(variant.split("_", 1)[1])
            if variant.startswith("k_")
            else method.get("max_k")
        ),
        "benchmark": benchmark["name"],
        "order": benchmark.get("order", "canonical"),
        "epochs": config["trainer"]["epochs"],
        "variant": variant,
        "cell_id": experiment.get("cell_id", ""),
        "protocol_hash": experiment.get("protocol_hash", ""),
        "asset_manifest_hash": experiment.get("asset_manifest_hash", ""),
        "selection_lock_hash": experiment.get("selection_lock_hash", ""),
        "deployment_commit": experiment.get("deployment_commit", ""),
        "deployment_tree": experiment.get("deployment_tree", ""),
        "deployment_archive_sha256": experiment.get(
            "deployment_archive_sha256", ""
        ),
    }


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
        rows.append(
            {
                "run_id": run_root.name,
                "status": manifest["status"],
                **_config_axes(config),
                **summary,
                "provenance": manifest.get("provenance", {}),
                "protocol": manifest.get("protocol", {}),
                "resource_costs": manifest.get("resource_costs", {}),
            }
        )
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
        run_root = path.parents[1]
        config = json.loads(
            (run_root / "resolved_config.yaml").read_text(encoding="utf-8")
        )
        axes = _config_axes(config)
        rows.extend(
            {"run_id": run_root.name, **axes, **record}
            for record in frame.to_dict(orient="records")
        )
    return rows
