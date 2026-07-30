import json
import math
import random
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Any

from sfor_cl.runtime.manifest import atomic_json, canonical_json, config_hash

if TYPE_CHECKING:
    from sfor_cl.config.schema import RootConfig
    from sfor_cl.runtime.experiments import ExperimentCell

VALIDATION_GRIDS = {
    "ewc": (
        {"ewc_lambda": 10.0},
        {"ewc_lambda": 100.0},
        {"ewc_lambda": 1000.0},
        {"ewc_lambda": 10000.0},
    ),
    "lwf": (
        {"lwf_weight": 0.25},
        {"lwf_weight": 0.5},
        {"lwf_weight": 1.0},
        {"lwf_weight": 2.0},
    ),
    "olora": (
        {"orthogonality_weight": 0.1},
        {"orthogonality_weight": 0.25},
        {"orthogonality_weight": 0.5},
        {"orthogonality_weight": 1.0},
    ),
    "n_lora": (
        {"n_lora_l1_weight": 1e-6},
        {"n_lora_l1_weight": 1e-5},
        {"n_lora_l1_weight": 1e-4},
        {"n_lora_l1_weight": 1e-3},
    ),
    "inflora": (
        {"inflora_lambda_start": 0.95, "inflora_lambda_end": 0.97},
        {"inflora_lambda_start": 0.97, "inflora_lambda_end": 0.98},
        {"inflora_lambda_start": 0.97, "inflora_lambda_end": 0.99},
        {"inflora_lambda_start": 0.98, "inflora_lambda_end": 0.99},
    ),
    "cl_lora": (
        {"cl_kd_weight": 1.0},
        {"cl_kd_weight": 2.5},
        {"cl_kd_weight": 5.0},
        {"cl_kd_weight": 10.0},
    ),
    "gorp": (
        {"gorp_energy": 0.90},
        {"gorp_energy": 0.93},
        {"gorp_energy": 0.95},
        {"gorp_energy": 0.97},
    ),
    "sfor": ({"tau": 0.90}, {"tau": 0.93}, {"tau": 0.95}, {"tau": 0.97}),
    "olora_bsr": ({"tau": 0.90}, {"tau": 0.93}, {"tau": 0.95}, {"tau": 0.97}),
    "sd_lora_bsr": ({"tau": 0.90}, {"tau": 0.93}, {"tau": 0.95}, {"tau": 0.97}),
}
FIXED_OFFICIAL_METHODS = frozenset(
    {
        "seq_lora",
        "inc_lora",
        "replay_5pct",
        "projected_lora",
        "sd_lora",
        "mature_sfor",
    }
)
MAIN_SELECTION_METHODS = (
    "seq_lora",
    "inc_lora",
    "replay_5pct",
    "lwf",
    "ewc",
    "projected_lora",
    "olora",
    "n_lora",
    "sd_lora",
    "inflora",
    "cl_lora",
    "gorp",
    "sfor",
    "mature_sfor",
    "olora_bsr",
    "sd_lora_bsr",
)
_METHOD_FIELD_ALIASES = {"cl_kd_weight": "cl_lora_kd_weight"}


@dataclass(frozen=True, slots=True)
class CandidateResult:
    candidate_id: str
    split_kind: str
    split_hash: str
    score: float
    config_hash: str
    artifact_path: str = ""


@dataclass(frozen=True, slots=True)
class SelectionRecord:
    selection_mode: str
    candidate_id: str
    config_hash: str
    split_hash: str
    scores: tuple[tuple[str, float], ...]


def validation_indices(
    length: int, *, task_index: int, seed: int = 42, fraction: float = 0.1
) -> tuple[int, ...]:
    if length <= 0 or not 0.0 < fraction < 1.0:
        raise ValueError("validation split requires positive length and fraction")
    count = round(length * fraction)
    return tuple(sorted(random.Random(seed + task_index).sample(range(length), count)))


def select_validation_candidate(records: list[CandidateResult]) -> SelectionRecord:
    if any(record.split_kind != "validation" for record in records):
        raise ValueError("selection accepts validation records only")
    if any("test" in record.artifact_path.lower() for record in records):
        raise ValueError("test artifact paths are forbidden")
    if len(records) != 4:
        raise ValueError("selection requires exactly four candidates")
    if len({record.split_hash for record in records}) != 1:
        raise ValueError("candidates must share one validation split hash")
    if len({record.candidate_id for record in records}) != 4:
        raise ValueError("candidate IDs must be unique")
    if any(not math.isfinite(record.score) for record in records):
        raise ValueError("validation candidate scores must be finite")
    if any(not record.config_hash for record in records):
        raise ValueError("validation candidate config hashes cannot be empty")
    ordered = sorted(records, key=lambda record: (-record.score, record.candidate_id))
    selected = ordered[0]
    return SelectionRecord(
        "validation_selected",
        selected.candidate_id,
        selected.config_hash,
        selected.split_hash,
        tuple(
            (record.candidate_id, record.score)
            for record in sorted(records, key=lambda item: item.candidate_id)
        ),
    )


def fixed_official_selection(method: str, config_hash: str) -> SelectionRecord:
    if method not in FIXED_OFFICIAL_METHODS:
        raise ValueError(f"{method} requires validation selection")
    return SelectionRecord("fixed_official", method, config_hash, "", ())


def validation_split_metadata(
    task_indices: tuple[tuple[str, tuple[int, ...]], ...],
    *,
    seed: int,
    fraction: float,
) -> dict[str, Any]:
    if not task_indices or any(not name for name, _ in task_indices):
        raise ValueError("validation split metadata requires named tasks")
    if len({name for name, _ in task_indices}) != len(task_indices):
        raise ValueError("validation split task names must be unique")
    payload = [
        {"task": name, "indices": list(indices)} for name, indices in task_indices
    ]
    digest = sha256(canonical_json(payload).encode()).hexdigest()
    return {
        "split_kind": "validation",
        "split_hash": digest,
        "split_seed": seed,
        "holdout_fraction": fraction,
        "tasks": {
            name: {"count": len(indices)} for name, indices in task_indices
        },
    }


def _candidate_overrides(method: str, candidate_id: str) -> tuple[str, ...]:
    try:
        candidate = VALIDATION_GRIDS[method][int(candidate_id)]
    except (KeyError, IndexError, ValueError) as exc:
        raise ValueError(
            f"invalid validation candidate {candidate_id!r} for {method}"
        ) from exc
    return tuple(
        f"method.{_METHOD_FIELD_ALIASES.get(name, name)}={value}"
        for name, value in sorted(candidate.items())
    )


def _candidate_id(method: str, resolved_method: dict[str, Any]) -> str:
    matches: list[str] = []
    for index, candidate in enumerate(VALIDATION_GRIDS[method]):
        if all(
            resolved_method.get(_METHOD_FIELD_ALIASES.get(name, name)) == value
            for name, value in candidate.items()
        ):
            matches.append(str(index))
    if len(matches) != 1:
        raise ValueError(
            f"validation config for {method} does not match one canonical candidate"
        )
    return matches[0]


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read structured validation artifact {path}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"validation artifact must contain an object: {path}")
    return value


def build_validation_selection_lock(
    runs_root: Path, lock_path: Path
) -> dict[str, Any]:
    records: dict[str, list[CandidateResult]] = {
        method: [] for method in VALIDATION_GRIDS
    }
    for manifest_path in sorted(runs_root.glob("*/manifest.json")):
        run_root = manifest_path.parent
        resolved_path = run_root / "resolved_config.yaml"
        if not resolved_path.is_file():
            continue
        resolved = _read_json(resolved_path)
        experiment = resolved.get("experiment", {})
        if (
            not isinstance(experiment, dict)
            or experiment.get("variant") != "validation_only"
        ):
            continue
        method_config = resolved.get("method", {})
        method = method_config.get("name") if isinstance(method_config, dict) else None
        if method not in VALIDATION_GRIDS:
            raise ValueError(f"unexpected validation-only method {method!r}")
        manifest = _read_json(manifest_path)
        if manifest.get("status") != "complete":
            raise ValueError(f"validation candidate is not complete: {run_root.name}")
        validation = manifest.get("validation", {})
        if not isinstance(validation, dict):
            raise ValueError(f"validation metadata is missing for {run_root.name}")
        summary_path = run_root / "metrics" / "summary.json"
        summary = _read_json(summary_path)
        try:
            score = float(summary["aa"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"validation AA is missing for {run_root.name}") from exc
        if not math.isfinite(score):
            raise ValueError(f"validation AA must be finite for {run_root.name}")
        manifest_hash = manifest.get("config_hash")
        if not isinstance(manifest_hash, str) or not manifest_hash:
            raise ValueError(f"validation config hash is missing for {run_root.name}")
        if manifest_hash != config_hash(resolved):
            raise ValueError(f"validation config hash mismatch for {run_root.name}")
        candidate_id = _candidate_id(method, method_config)
        records[method].append(
            CandidateResult(
                candidate_id=candidate_id,
                split_kind=str(validation.get("split_kind", "")),
                split_hash=str(validation.get("split_hash", "")),
                score=score,
                config_hash=manifest_hash,
                artifact_path=f"{run_root.name}/metrics/summary.json",
            )
        )

    selections = {
        method: select_validation_candidate(method_records)
        for method, method_records in records.items()
    }
    split_hashes = {record.split_hash for record in selections.values()}
    if len(split_hashes) != 1 or not next(iter(split_hashes)):
        raise ValueError("all methods must share one non-empty validation split hash")
    split_hash = next(iter(split_hashes))
    methods: dict[str, Any] = {}
    for method in MAIN_SELECTION_METHODS:
        if method in selections:
            record = selections[method]
            methods[method] = {
                **asdict(record),
                "validation_config_hash": record.config_hash,
                "validation_split_hash": record.split_hash,
                "overrides": list(_candidate_overrides(method, record.candidate_id)),
            }
        else:
            fixed_hash = _fixed_method_config_hash(method)
            methods[method] = {
                "selection_mode": "fixed_official",
                "candidate_id": method,
                "config_hash": fixed_hash,
                "validation_config_hash": fixed_hash,
                "validation_split_hash": split_hash,
                "scores": [],
                "overrides": [],
            }
    lock = {
        "schema_version": 1,
        "source_variant": "validation_only",
        "validation_split_hash": split_hash,
        "methods": methods,
    }
    atomic_json(lock_path, lock)
    return lock


def _validated_lock(lock_path: Path) -> dict[str, Any]:
    if not lock_path.is_file():
        raise FileNotFoundError(f"selection lock does not exist: {lock_path}")
    lock = _read_json(lock_path)
    methods = lock.get("methods")
    if (
        lock.get("schema_version") != 1
        or not isinstance(methods, dict)
        or set(methods) != set(MAIN_SELECTION_METHODS)
    ):
        raise ValueError(
            "selection lock must contain all "
            f"{len(MAIN_SELECTION_METHODS)} approved methods"
        )
    split_hash = lock.get("validation_split_hash")
    if not isinstance(split_hash, str) or not split_hash:
        raise ValueError("selection lock has no validation split hash")
    for method in MAIN_SELECTION_METHODS:
        entry = methods[method]
        if not isinstance(entry, dict):
            raise ValueError(f"selection lock entry for {method} is invalid")
        expected_mode = (
            "fixed_official"
            if method in FIXED_OFFICIAL_METHODS
            else "validation_selected"
        )
        if entry.get("selection_mode") != expected_mode:
            raise ValueError(f"selection mode for {method} must be {expected_mode}")
        if entry.get("validation_split_hash") != split_hash:
            raise ValueError(f"validation split hash differs for {method}")
        selected_hash = entry.get("validation_config_hash")
        if not _is_sha256(selected_hash):
            raise ValueError(f"selection config hash is invalid for {method}")
        if method in VALIDATION_GRIDS:
            expected = list(
                _candidate_overrides(method, str(entry.get("candidate_id")))
            )
            if entry.get("overrides") != expected:
                raise ValueError(f"selected overrides are not canonical for {method}")
        elif entry.get("overrides") != []:
            raise ValueError(f"fixed-official method {method} cannot have overrides")
    return lock


def apply_validation_selection_lock(
    cells: tuple["ExperimentCell", ...], lock_path: Path
) -> tuple["ExperimentCell", ...]:
    lock = _validated_lock(lock_path)
    methods = lock["methods"]
    selected: list[ExperimentCell] = []
    for cell in cells:
        if cell.method not in methods:
            raise ValueError(
                f"main cell method is absent from selection lock: {cell.method}"
            )
        entry = methods[cell.method]
        audit_overrides = (
            f"experiment.selection_mode={entry['selection_mode']}",
            "experiment.selection_candidate_id="
            + json.dumps(str(entry["candidate_id"])),
            "experiment.selection_config_hash="
            + json.dumps(str(entry["validation_config_hash"])),
            "experiment.validation_split_hash="
            + json.dumps(str(lock["validation_split_hash"])),
        )
        selected.append(
            replace(
                cell,
                overrides=cell.overrides
                + tuple(entry["overrides"])
                + audit_overrides,
            )
        )
    return tuple(selected)


def require_main_selection(config: "RootConfig") -> None:
    if config.experiment.variant != "main_outcomes":
        return
    method = config.method.name
    if method not in MAIN_SELECTION_METHODS:
        raise ValueError(f"{method} is not an approved main-table method")
    expected_mode = (
        "fixed_official"
        if method in FIXED_OFFICIAL_METHODS
        else "validation_selected"
    )
    if config.experiment.selection_mode != expected_mode:
        raise ValueError(
            "main_outcomes requires an audited validation selection lock"
        )
    if not config.experiment.validation_split_hash:
        raise ValueError("main_outcomes selection lock has no validation split hash")
    selected_hash = config.experiment.selection_config_hash
    if not _is_sha256(selected_hash):
        raise ValueError("main_outcomes selection config hash is invalid")
    if method in VALIDATION_GRIDS:
        candidate_id = config.experiment.selection_candidate_id
        expected_overrides = _candidate_overrides(method, candidate_id)
        for override in expected_overrides:
            field, raw_value = override.removeprefix("method.").split("=", 1)
            expected_value = json.loads(raw_value)
            if getattr(config.method, field) != expected_value:
                raise ValueError(
                    "main_outcomes selected value differs from lock for "
                    f"{method}.{field}"
                )


def _fixed_method_config_hash(method: str) -> str:
    from sfor_cl.config.presets import compose_paper_config

    resolved = compose_paper_config([f"method={method}"])
    return config_hash(asdict(resolved.method))


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(
        character in "0123456789abcdef" for character in value.lower()
    )
