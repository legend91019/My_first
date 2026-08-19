import json
import math
import random
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from pathlib import Path, PurePosixPath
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
    "gorp",
    "sfor",
    "mature_sfor",
    "olora_bsr",
    "sd_lora_bsr",
)
EXCLUDED_MAIN_METHODS = {
    "cl_lora": "excluded after failed causal-LM fidelity gate",
}
_METHOD_FIELD_ALIASES = {"cl_kd_weight": "cl_lora_kd_weight"}
_SELECTION_BENCHMARK = "official_cl_benchmark_v3"
_DEPLOYMENT_KEYS = ("commit_sha", "tree_sha", "archive_sha256")
_SELECTION_AXES = {
    "model": "qwen3_4b_base",
    "order": "order_1",
    "seed": 42,
}
_SHARED_METHOD_CONFIG = {
    "rank": 8,
    "alpha": 32,
    "dropout": 0.1,
    "target_modules": ["q_proj", "v_proj"],
}
_SHARED_TRAINER_CONFIG = {
    "optimizer": "adamw",
    "epochs": 1,
    "micro_batch_size": 1,
    "gradient_accumulation_steps": 8,
    "learning_rate": 1e-4,
    "beta1": 0.9,
    "beta2": 0.999,
    "epsilon": 1e-8,
    "weight_decay": 0.0,
    "precision": "bf16",
    "scheduler": "constant",
    "max_input_length": 512,
}
_SHARED_EVALUATION_CONFIG = {
    "max_new_tokens": 50,
    "batch_size": 4,
    "save_predictions": True,
    "decoding": "free_greedy",
}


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
    candidate_metadata: dict[tuple[str, str], dict[str, Any]] = {}
    shared_contract: dict[str, Any] | None = None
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
        contract = _validation_contract(resolved, manifest)
        if shared_contract is None:
            shared_contract = contract
        elif contract != shared_contract:
            raise ValueError(
                f"validation protocol contract differs for {run_root.name}"
            )
        candidate_id = _candidate_id(method, method_config)
        method_hash = config_hash(method_config)
        candidate_metadata[(method, manifest_hash)] = {
            "resolved_method_config_hash": method_hash,
            "source_run_id": run_root.name,
            "source_deployment_identity": contract["deployment_identity"],
        }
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
    if shared_contract is None:
        raise ValueError("no complete validation candidates were found")
    split_hashes = {record.split_hash for record in selections.values()}
    if len(split_hashes) != 1 or not next(iter(split_hashes)):
        raise ValueError("all methods must share one non-empty validation split hash")
    split_hash = next(iter(split_hashes))
    methods: dict[str, Any] = {}
    for method in MAIN_SELECTION_METHODS:
        if method in selections:
            record = selections[method]
            metadata = candidate_metadata[(method, record.config_hash)]
            candidates = []
            for candidate in sorted(
                records[method], key=lambda item: item.candidate_id
            ):
                candidate_source = candidate_metadata[
                    (method, candidate.config_hash)
                ]
                candidates.append(
                    {
                        "candidate_id": candidate.candidate_id,
                        "score": candidate.score,
                        "split_kind": candidate.split_kind,
                        "split_hash": candidate.split_hash,
                        "source_run_id": candidate_source["source_run_id"],
                        "source_config_hash": candidate.config_hash,
                        "resolved_method_config_hash": candidate_source[
                            "resolved_method_config_hash"
                        ],
                        "source_deployment_identity": candidate_source[
                            "source_deployment_identity"
                        ],
                        "artifact_path": candidate.artifact_path,
                    }
                )
            methods[method] = {
                **asdict(record),
                "scores": [list(item) for item in record.scores],
                "candidates": candidates,
                "validation_config_hash": record.config_hash,
                "source_config_hash": record.config_hash,
                "validation_split_hash": record.split_hash,
                "overrides": list(_candidate_overrides(method, record.candidate_id)),
                **metadata,
            }
        else:
            fixed_hash = _fixed_method_config_hash(method)
            methods[method] = {
                "selection_mode": "fixed_official",
                "candidate_id": method,
                "config_hash": fixed_hash,
                "validation_config_hash": fixed_hash,
                "source_config_hash": fixed_hash,
                "validation_split_hash": split_hash,
                "scores": [],
                "candidates": [],
                "overrides": [],
                "resolved_method_config_hash": fixed_hash,
                "source_run_id": "",
                "source_deployment_identity": shared_contract[
                    "deployment_identity"
                ],
            }
    lock = {
        "schema_version": 3,
        "source_variant": "validation_only",
        "benchmark": shared_contract["benchmark"],
        "protocol_hash": shared_contract["protocol_hash"],
        "asset_manifest_hash": shared_contract["asset_manifest_hash"],
        "validation_split": shared_contract["validation_split"],
        "validation_split_hash": split_hash,
        "validation_axes": shared_contract["validation_axes"],
        "shared_config": shared_contract["shared_config"],
        "shared_config_hash": shared_contract["shared_config_hash"],
        "deployment_identity": shared_contract["deployment_identity"],
        "excluded_methods": EXCLUDED_MAIN_METHODS,
        "methods": methods,
    }
    lock["contract_hash"] = config_hash(
        {
            key: value
            for key, value in lock.items()
            if key not in {"methods", "contract_hash", "lock_hash"}
        }
    )
    lock["lock_hash"] = config_hash(
        {key: value for key, value in lock.items() if key != "lock_hash"}
    )
    atomic_json(lock_path, lock)
    return lock


def _validation_contract(
    resolved: dict[str, Any], manifest: dict[str, Any]
) -> dict[str, Any]:
    experiment = resolved.get("experiment", {})
    benchmark = resolved.get("benchmark", {})
    evaluation = resolved.get("evaluation", {})
    model = resolved.get("model", {})
    method = resolved.get("method", {})
    trainer = resolved.get("trainer", {})
    if not all(
        isinstance(section, dict)
        for section in (experiment, benchmark, evaluation, model, method, trainer)
    ):
        raise ValueError("validation resolved config has invalid sections")
    benchmark_name = benchmark.get("name")
    if benchmark_name != _SELECTION_BENCHMARK:
        raise ValueError(
            "validation selection requires official_cl_benchmark_v3 benchmark"
        )
    protocol_hash = experiment.get("protocol_hash")
    asset_hash = experiment.get("asset_manifest_hash")
    if protocol_hash != benchmark_name or not _is_sha256(asset_hash):
        raise ValueError("validation protocol or asset hash is invalid")
    deployment = _deployment_identity(experiment)
    validation_axes = {
        "model": model.get("alias"),
        "order": benchmark.get("order"),
        "seed": resolved.get("seed"),
    }
    if validation_axes != _SELECTION_AXES:
        raise ValueError("validation axes differ from Qwen3-4B/Order-1/seed-42")
    shared_config = _shared_config(method, trainer, evaluation)
    expected_shared_config = {
        "method": _SHARED_METHOD_CONFIG,
        "trainer": _SHARED_TRAINER_CONFIG,
        "evaluation": _SHARED_EVALUATION_CONFIG,
    }
    if shared_config != expected_shared_config:
        raise ValueError("validation shared config differs from faithful v3")
    protocol = manifest.get("protocol_contract")
    if not isinstance(protocol, dict):
        raise ValueError("validation manifest protocol contract is missing")
    expected_protocol = {
        "protocol_hash": protocol_hash,
        "asset_manifest_hash": asset_hash,
        "tasks": [task["name"] for task in benchmark.get("tasks", [])],
        "prompt_template": benchmark.get("prompt_template"),
        "evaluation_decoding": evaluation.get("decoding"),
    }
    for key, value in expected_protocol.items():
        if protocol.get(key) != value:
            raise ValueError(f"validation manifest protocol differs for {key}")
    split = manifest.get("validation")
    if not isinstance(split, dict) or split.get("split_kind") != "validation":
        raise ValueError("validation split metadata is missing")
    if (
        split.get("split_seed") != benchmark.get("split_seed")
        or split.get("holdout_fraction") != 0.1
        or not isinstance(split.get("split_hash"), str)
        or not split["split_hash"]
    ):
        raise ValueError("validation split seed, fraction, or hash is invalid")
    expected_counts = {
        task["name"]: {"count": round(int(task["train_samples"]) * 0.1)}
        for task in benchmark.get("tasks", [])
    }
    if split.get("tasks") != expected_counts:
        raise ValueError("validation split task counts differ from the v3 holdout")
    return {
        "benchmark": benchmark_name,
        "protocol_hash": protocol_hash,
        "asset_manifest_hash": asset_hash,
        "validation_split": split,
        "validation_axes": validation_axes,
        "shared_config": shared_config,
        "shared_config_hash": config_hash(shared_config),
        "deployment_identity": deployment,
    }


def _shared_config(
    method: dict[str, Any],
    trainer: dict[str, Any],
    evaluation: dict[str, Any],
) -> dict[str, Any]:
    return {
        "method": {
            key: (
                list(method.get(key, []))
                if key == "target_modules"
                else method.get(key)
            )
            for key in _SHARED_METHOD_CONFIG
        },
        "trainer": {
            key: ("adamw" if key == "optimizer" else trainer.get(key))
            for key in _SHARED_TRAINER_CONFIG
        },
        "evaluation": {
            key: evaluation.get(key) for key in _SHARED_EVALUATION_CONFIG
        },
    }


def _deployment_identity(experiment: dict[str, Any]) -> dict[str, str]:
    identity = {
        "commit_sha": experiment.get("deployment_commit"),
        "tree_sha": experiment.get("deployment_tree"),
        "archive_sha256": experiment.get("deployment_archive_sha256"),
    }
    _validate_deployment_identity(identity)
    return identity  # type: ignore[return-value]


def _validate_deployment_identity(identity: dict[str, Any]) -> None:
    if set(identity) != set(_DEPLOYMENT_KEYS):
        raise ValueError("deployment identity fields are incomplete")
    for key in ("commit_sha", "tree_sha"):
        value = identity[key]
        if not isinstance(value, str) or len(value) != 40 or not _is_hex(value):
            raise ValueError(f"deployment {key} is invalid")
    if not _is_sha256(identity["archive_sha256"]):
        raise ValueError("deployment archive_sha256 is invalid")


def load_deployment_identity(path: Path) -> dict[str, str]:
    if not path.is_file():
        raise FileNotFoundError(f"deployment record does not exist: {path}")
    payload = _read_json(path)
    _verify_deployment_payload(path.parent, payload)
    identity = {key: payload.get(key) for key in _DEPLOYMENT_KEYS}
    _validate_deployment_identity(identity)
    return {key: str(identity[key]) for key in _DEPLOYMENT_KEYS}


def _verify_deployment_payload(root: Path, payload: dict[str, Any]) -> None:
    if payload.get("schema_version") != 1:
        raise ValueError("deployment record must use schema 1")
    tracked_files = payload.get("tracked_files")
    if not isinstance(tracked_files, list) or not tracked_files:
        raise ValueError("deployment tracked file manifest is missing")
    expected_manifest_hash = payload.get("tracked_file_manifest_sha256")
    actual_manifest_hash = sha256(
        json.dumps(
            tracked_files, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()
    if (
        not _is_sha256(expected_manifest_hash)
        or expected_manifest_hash != actual_manifest_hash
    ):
        raise ValueError("deployment tracked file manifest hash differs")
    resolved_root = root.resolve()
    seen: set[str] = set()
    for record in tracked_files:
        if not isinstance(record, dict):
            raise ValueError("deployment tracked file record is invalid")
        relative = record.get("path")
        if not isinstance(relative, str) or relative in seen:
            raise ValueError("deployment tracked file path is invalid or duplicated")
        seen.add(relative)
        portable = PurePosixPath(relative)
        if portable.is_absolute() or not portable.parts or any(
            part in {"", ".", ".."} for part in portable.parts
        ):
            raise ValueError("deployment tracked file path is unsafe")
        target = resolved_root.joinpath(*portable.parts).resolve()
        if not target.is_relative_to(resolved_root) or not target.is_file():
            raise ValueError(f"deployment tracked file is missing: {relative}")
        expected_size = record.get("size")
        expected_sha = record.get("sha256")
        if (
            not isinstance(expected_size, int)
            or expected_size < 0
            or not _is_sha256(expected_sha)
            or target.stat().st_size != expected_size
            or _file_sha256(target) != expected_sha
        ):
            raise ValueError(f"deployment tracked file differs: {relative}")


def _file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def apply_deployment_identity(
    cells: tuple["ExperimentCell", ...], identity: dict[str, str]
) -> tuple["ExperimentCell", ...]:
    _validate_deployment_identity(identity)
    overrides = (
        "experiment.deployment_commit=" + json.dumps(identity["commit_sha"]),
        "experiment.deployment_tree=" + json.dumps(identity["tree_sha"]),
        "experiment.deployment_archive_sha256="
        + json.dumps(identity["archive_sha256"]),
    )
    return tuple(
        replace(cell, overrides=cell.overrides + overrides) for cell in cells
    )


def _validated_lock(
    lock_path: Path,
    cells: tuple["ExperimentCell", ...],
    deployment_identity: dict[str, str],
) -> dict[str, Any]:
    if not lock_path.is_file():
        raise FileNotFoundError(f"selection lock does not exist: {lock_path}")
    lock = _read_json(lock_path)
    methods = lock.get("methods")
    if lock.get("schema_version") != 3:
        raise ValueError("selection lock must use schema 3")
    if lock.get("excluded_methods") != EXCLUDED_MAIN_METHODS:
        raise ValueError("selection lock excluded methods differ")
    if not isinstance(methods, dict) or set(methods) != set(
        MAIN_SELECTION_METHODS
    ):
        raise ValueError(
            "selection lock must contain all "
            f"{len(MAIN_SELECTION_METHODS)} approved methods"
        )
    expected_lock_hash = config_hash(
        {key: value for key, value in lock.items() if key != "lock_hash"}
    )
    if lock.get("lock_hash") != expected_lock_hash:
        raise ValueError("selection lock hash differs")
    _validate_deployment_identity(deployment_identity)
    if lock.get("deployment_identity") != deployment_identity:
        raise ValueError("selection lock deployment identity differs")
    if (
        lock.get("benchmark") != _SELECTION_BENCHMARK
        or lock.get("protocol_hash") != _SELECTION_BENCHMARK
    ):
        raise ValueError("selection lock benchmark or protocol is not faithful v3")
    if not _is_sha256(lock.get("asset_manifest_hash")):
        raise ValueError("selection lock asset hash is invalid")
    validation_split = lock.get("validation_split")
    if (
        not isinstance(validation_split, dict)
        or validation_split.get("split_hash") != lock.get("validation_split_hash")
    ):
        raise ValueError("selection lock validation split contract is invalid")
    expected_contract_hash = config_hash(
        {
            key: value
            for key, value in lock.items()
            if key not in {"methods", "contract_hash", "lock_hash"}
        }
    )
    if lock.get("contract_hash") != expected_contract_hash:
        raise ValueError("selection lock contract hash differs")
    expected_shared = {
        "method": _SHARED_METHOD_CONFIG,
        "trainer": _SHARED_TRAINER_CONFIG,
        "evaluation": _SHARED_EVALUATION_CONFIG,
    }
    if lock.get("validation_axes") != _SELECTION_AXES:
        raise ValueError("selection lock validation axes differ")
    if (
        lock.get("shared_config") != expected_shared
        or lock.get("shared_config_hash") != config_hash(expected_shared)
    ):
        raise ValueError("selection lock shared config differs")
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
            _validate_candidate_evidence(
                method, entry, split_hash, deployment_identity
            )
        elif entry.get("overrides") != []:
            raise ValueError(f"fixed-official method {method} cannot have overrides")
        else:
            _validate_fixed_selection(method, entry)
        if entry.get("source_deployment_identity") != deployment_identity:
            raise ValueError(f"selection deployment identity differs for {method}")
        if not _is_sha256(entry.get("resolved_method_config_hash")):
            raise ValueError(f"selected method config hash is invalid for {method}")
    _validate_target_cells(cells, lock)
    return lock


def _validate_candidate_evidence(
    method: str,
    entry: dict[str, Any],
    split_hash: str,
    deployment_identity: dict[str, str],
) -> None:
    candidates = entry.get("candidates")
    if not isinstance(candidates, list) or len(candidates) != 4:
        raise ValueError(f"candidate evidence is incomplete for {method}")
    if any(not isinstance(item, dict) for item in candidates):
        raise ValueError(f"candidate evidence is invalid for {method}")
    if {str(item.get("candidate_id")) for item in candidates} != {
        "0",
        "1",
        "2",
        "3",
    }:
        raise ValueError(f"candidate evidence IDs are invalid for {method}")
    records: list[CandidateResult] = []
    by_id: dict[str, dict[str, Any]] = {}
    for candidate in candidates:
        candidate_id = str(candidate.get("candidate_id"))
        source_hash = candidate.get("source_config_hash")
        method_hash = candidate.get("resolved_method_config_hash")
        if (
            not _is_sha256(source_hash)
            or not _is_sha256(method_hash)
            or candidate.get("source_deployment_identity") != deployment_identity
            or not candidate.get("source_run_id")
        ):
            raise ValueError(f"candidate evidence metadata is invalid for {method}")
        try:
            score = float(candidate["score"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"candidate evidence score is invalid for {method}"
            ) from exc
        records.append(
            CandidateResult(
                candidate_id=candidate_id,
                split_kind=str(candidate.get("split_kind", "")),
                split_hash=str(candidate.get("split_hash", "")),
                score=score,
                config_hash=str(source_hash),
                artifact_path=str(candidate.get("artifact_path", "")),
            )
        )
        by_id[candidate_id] = candidate
    selected = select_validation_candidate(records)
    expected_scores = [list(item) for item in selected.scores]
    winner = by_id[selected.candidate_id]
    if (
        entry.get("scores") != expected_scores
        or entry.get("candidate_id") != selected.candidate_id
        or entry.get("validation_split_hash") != split_hash
        or entry.get("split_hash") != split_hash
        or entry.get("config_hash") != selected.config_hash
        or entry.get("validation_config_hash") != selected.config_hash
        or entry.get("source_config_hash") != selected.config_hash
        or entry.get("source_run_id") != winner["source_run_id"]
        or entry.get("resolved_method_config_hash")
        != winner["resolved_method_config_hash"]
    ):
        raise ValueError(f"candidate evidence differs from winner for {method}")


def _validate_fixed_selection(method: str, entry: dict[str, Any]) -> None:
    expected_hash = _fixed_method_config_hash(method)
    if (
        entry.get("candidate_id") != method
        or entry.get("scores") != []
        or entry.get("candidates") != []
        or entry.get("source_run_id") != ""
        or any(
            entry.get(key) != expected_hash
            for key in (
                "config_hash",
                "validation_config_hash",
                "source_config_hash",
                "resolved_method_config_hash",
            )
        )
    ):
        raise ValueError(f"fixed selection evidence is invalid for {method}")


def _validate_target_cells(
    cells: tuple["ExperimentCell", ...], lock: dict[str, Any]
) -> None:
    from sfor_cl.config.presets import compose_paper_config

    if not cells:
        raise ValueError("selection lock cannot be applied to an empty cell slice")
    first = compose_paper_config(cells[0].command().split()[4:])
    split = lock["validation_split"]
    expected_counts = {
        task.name: {"count": round(task.train_samples * 0.1)}
        for task in first.benchmark.tasks
    }
    if (
        split.get("split_kind") != "validation"
        or split.get("split_seed") != first.benchmark.split_seed
        or split.get("holdout_fraction") != 0.1
        or split.get("tasks") != expected_counts
    ):
        raise ValueError("selection lock validation split differs from target cells")
    for cell in cells:
        base = compose_paper_config(cell.command().split()[4:])
        if base.benchmark.name != lock["benchmark"]:
            raise ValueError("selection lock benchmark differs from target cells")
        if base.experiment.protocol_hash != lock["protocol_hash"]:
            raise ValueError("selection lock protocol differs from target cells")
        if base.experiment.asset_manifest_hash != lock["asset_manifest_hash"]:
            raise ValueError("selection lock asset differs from target cells")
        entry = lock["methods"].get(cell.method)
        if not isinstance(entry, dict):
            raise ValueError(f"main cell method is absent from lock: {cell.method}")
        selected = replace(
            cell, overrides=cell.overrides + tuple(entry["overrides"])
        )
        selected_config = compose_paper_config(selected.command().split()[4:])
        for override in entry["overrides"]:
            field, raw_value = override.removeprefix("method.").split("=", 1)
            if getattr(selected_config.method, field) != json.loads(raw_value):
                raise ValueError(
                    f"selected method override differs for {cell.method}.{field}"
                )
        if (
            selected_config.experiment.variant != "fixed_total_rank"
            and config_hash(asdict(selected_config.method))
            != entry.get("resolved_method_config_hash")
        ):
            raise ValueError(f"selected method config differs for {cell.method}")


def apply_validation_selection_lock(
    cells: tuple["ExperimentCell", ...],
    lock_path: Path,
    *,
    deployment_identity: dict[str, str],
) -> tuple["ExperimentCell", ...]:
    lock = _validated_lock(lock_path, cells, deployment_identity)
    methods = lock["methods"]
    lock_hash = str(lock["lock_hash"])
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
            "experiment.selection_lock_hash=" + json.dumps(lock_hash),
            "experiment.deployment_commit="
            + json.dumps(deployment_identity["commit_sha"]),
            "experiment.deployment_tree="
            + json.dumps(deployment_identity["tree_sha"]),
            "experiment.deployment_archive_sha256="
            + json.dumps(deployment_identity["archive_sha256"]),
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
    if not _is_sha256(config.experiment.selection_lock_hash):
        raise ValueError("main_outcomes selection lock hash is invalid")
    _validate_deployment_identity(
        {
            "commit_sha": config.experiment.deployment_commit,
            "tree_sha": config.experiment.deployment_tree,
            "archive_sha256": config.experiment.deployment_archive_sha256,
        }
    )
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

    resolved = compose_paper_config(
        [
            "model=qwen3_4b_base",
            f"benchmark={_SELECTION_BENCHMARK}",
            f"method={method}",
        ]
    )
    return config_hash(asdict(resolved.method))


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(
        character in "0123456789abcdef" for character in value.lower()
    )


def _is_hex(value: str) -> bool:
    return all(character in "0123456789abcdef" for character in value.lower())
