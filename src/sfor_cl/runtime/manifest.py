import json
import os
import platform
import re
import sys
from hashlib import sha256
from pathlib import Path
from typing import Any

from sfor_cl.runtime.checksums import tree_checksums


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def config_hash(config: dict[str, Any]) -> str:
    return sha256(canonical_json(config).encode()).hexdigest()


def stable_run_id(config: dict[str, Any]) -> str:
    experiment_config = config.get("experiment", "run")
    experiment_name = (
        experiment_config.get("name", "run")
        if isinstance(experiment_config, dict)
        else experiment_config
    )
    experiment = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(experiment_name)).strip("-")
    seed = config.get("seed", "na")
    return f"{experiment}-s{seed}-{config_hash(config)[:10]}"


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def environment_record() -> dict[str, Any]:
    packages: dict[str, str] = {}
    try:
        from importlib.metadata import distributions

        packages = {
            item.metadata["Name"]: item.version
            for item in distributions()
            if item.metadata["Name"]
        }
    except Exception:
        packages = {}
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "executable": sys.executable,
        "packages": dict(sorted(packages.items())),
    }


def _deep_merge(target: dict[str, Any], payload: dict[str, Any]) -> None:
    for key, value in payload.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _deep_merge(target[key], value)
        else:
            target[key] = value


class RunStore:
    def __init__(self, output_root: Path, run_id: str, config: dict[str, Any]) -> None:
        self.root = output_root / run_id
        self.config = config

    def initialize(self) -> None:
        if (self.root / "manifest.json").exists():
            self.assert_resumable(self.config)
            return
        self.root.mkdir(parents=True, exist_ok=False)
        for name in ("stages", "predictions", "metrics", "probes"):
            (self.root / name).mkdir()
        atomic_json(self.root / "resolved_config.yaml", self.config)
        atomic_json(self.root / "environment.json", environment_record())
        atomic_json(
            self.root / "manifest.json",
            {
                "schema_version": 1,
                "status": "running",
                "config_hash": config_hash(self.config),
            },
        )

    def assert_resumable(self, config: dict[str, Any]) -> None:
        manifest = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        if manifest["config_hash"] != config_hash(config):
            raise RuntimeError("resume config does not match the original run")

    def update_manifest(self, payload: dict[str, Any]) -> None:
        path = self.root / "manifest.json"
        current = json.loads(path.read_text(encoding="utf-8"))
        if (
            "config_hash" in payload
            and payload["config_hash"] != current["config_hash"]
        ):
            raise ValueError("config_hash is immutable")
        _deep_merge(current, payload)
        atomic_json(path, current)

    def write_stage(
        self, stage_index: int, task_name: str, payload: dict[str, Any]
    ) -> None:
        final = self.root / "stages" / f"stage_{stage_index + 1:02d}"
        temporary = final.with_name(final.name + ".tmp")
        if temporary.exists() or final.exists():
            raise FileExistsError(f"stage already exists: {final}")
        temporary.mkdir()
        atomic_json(
            temporary / "stage.json",
            {"stage_index": stage_index, "task": task_name, **payload},
        )
        os.replace(temporary, final)

    def finalize(self) -> None:
        manifest_path = self.root / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["status"] = "complete"
        atomic_json(manifest_path, manifest)
        atomic_json(
            self.root / "checksums.json",
            tree_checksums(self.root, frozenset({"checksums.json"})),
        )
