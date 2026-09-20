import itertools
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, cast

from sfor_cl.runtime.experiments import PAPER_SEEDS, ExperimentCell
from sfor_cl.runtime.manifest import atomic_json, config_hash

BOD_METHODS = ("bod_projected_lora", "bod_olora")
BOD_MODELS = ("qwen3_4b_base", "qwen3_8b_base")
BOD_ORDERS = ("order_1", "order_2", "order_3")
BOD_BENCHMARK = "official_cl_benchmark_v3"
BOD_NAMESPACE = "bod_bsr_v1"
_WEIGHTS = (0.01, 0.1, 1.0, 10.0)
BOD_VALIDATION_GRIDS = {
    method: tuple({"bsr_effective_weight": value} for value in _WEIGHTS)
    for method in BOD_METHODS
}
_BASE_OVERRIDES = (
    f"experiment.output_root=runs/{BOD_NAMESPACE}",
    f"experiment.protocol_hash={BOD_BENCHMARK}",
)


@dataclass(frozen=True, slots=True)
class BodCandidateRecord:
    method: str
    candidate_id: str
    score: float
    split_hash: str
    source_config_hash: str
    source_run_id: str
    deployment_identity: dict[str, str]


def _cell(
    *,
    method: str,
    model: str = "qwen3_4b_base",
    order: str = "order_1",
    seed: int = 42,
    variant: str,
    overrides: tuple[str, ...] = (),
) -> ExperimentCell:
    return ExperimentCell(
        recipe=BOD_NAMESPACE,
        model=model,
        benchmark=BOD_BENCHMARK,
        method=method,
        seed=seed,
        rank=8,
        order=order,
        variant=variant,
        artifacts=("bod_bsr_extension",),
        namespace="revision",
        overrides=_BASE_OVERRIDES + overrides,
    )


def expand_bod_validation_cells() -> tuple[ExperimentCell, ...]:
    return tuple(
        _cell(
            method=method,
            variant="validation_only",
            overrides=(
                f"method.bsr_effective_weight={candidate['bsr_effective_weight']}",
                f"experiment.selection_candidate_id={candidate_id}",
            ),
        )
        for method in BOD_METHODS
        for candidate_id, candidate in enumerate(BOD_VALIDATION_GRIDS[method])
    )


def _validated_weights(selected_weights: dict[str, float]) -> dict[str, float]:
    if set(selected_weights) != set(BOD_METHODS):
        raise ValueError("selected BSR weights must cover exactly both BOD methods")
    allowed = set(_WEIGHTS)
    result = {method: float(selected_weights[method]) for method in BOD_METHODS}
    if any(
        not math.isfinite(value) or value not in allowed for value in result.values()
    ):
        raise ValueError("selected BSR weight is outside the frozen candidate grid")
    return result


def expand_bod_gate_cells(
    selected_weights: dict[str, float],
) -> tuple[ExperimentCell, ...]:
    weights = _validated_weights(selected_weights)
    return tuple(
        _cell(
            method=method,
            variant="bod_bsr_gate",
            overrides=(f"method.bsr_effective_weight={weights[method]}",),
        )
        for method in BOD_METHODS
    )


def expand_bod_anchor_cells(
    selected_weights: dict[str, float],
) -> tuple[ExperimentCell, ...]:
    weights = _validated_weights(selected_weights)
    return (
        _cell(method="projected_lora", variant="bod_bsr_anchor"),
        _cell(method="olora", variant="bod_bsr_anchor"),
        _cell(
            method="bod_projected_lora",
            variant="bod_bsr_wrp_only",
            overrides=("method.bsr_effective_weight=0.0",),
        ),
        _cell(
            method="bod_olora",
            variant="bod_bsr_selected_anchor",
            overrides=(f"method.bsr_effective_weight={weights['bod_olora']}",),
        ),
    )


def expand_bod_extension_cells(
    selected_weights: dict[str, float],
    *,
    allow_full_grid: bool = False,
) -> tuple[ExperimentCell, ...]:
    if not allow_full_grid:
        raise PermissionError("BOD extension requires explicit confirmation")
    weights = _validated_weights(selected_weights)
    return tuple(
        _cell(
            method=method,
            model=model,
            order=order,
            seed=seed,
            variant="bod_bsr_extension",
            overrides=(f"method.bsr_effective_weight={weights[method]}",),
        )
        for method, model, order, seed in itertools.product(
            BOD_METHODS, BOD_MODELS, BOD_ORDERS, PAPER_SEEDS
        )
    )


def build_bod_selection_lock(
    records: list[BodCandidateRecord],
    *,
    protocol_hash: str,
    asset_manifest_hash: str,
    lock_path: Path | None = None,
) -> dict[str, Any]:
    _require_sha(asset_manifest_hash, "asset manifest")
    if protocol_hash != BOD_BENCHMARK:
        raise ValueError("BOD selection requires the faithful v3 protocol")
    if len(records) != len(BOD_METHODS) * 4:
        raise ValueError("BOD selection requires exactly eight candidate records")
    deployments = {_deployment_key(record.deployment_identity) for record in records}
    if len(deployments) != 1:
        raise ValueError("BOD validation candidates use mixed deployment identities")
    split_hashes = {record.split_hash for record in records}
    if len(split_hashes) != 1:
        raise ValueError("BOD validation candidates use mixed validation splits")
    split_hash = next(iter(split_hashes))
    _require_sha(split_hash, "validation split")
    deployment = dict(records[0].deployment_identity)
    methods: dict[str, Any] = {}
    for method in BOD_METHODS:
        candidates = sorted(
            (record for record in records if record.method == method),
            key=lambda record: record.candidate_id,
        )
        if {record.candidate_id for record in candidates} != {"0", "1", "2", "3"}:
            raise ValueError(f"candidate evidence is incomplete for {method}")
        for record in candidates:
            if not math.isfinite(record.score):
                raise ValueError(f"candidate score is non-finite for {method}")
            _require_sha(record.source_config_hash, "source config")
            if not record.source_run_id:
                raise ValueError(f"candidate source run is missing for {method}")
            if record.split_hash != split_hash:
                raise ValueError(
                    "BOD validation candidates use mixed validation splits"
                )
            if record.deployment_identity != deployment:
                raise ValueError("BOD validation candidates use mixed deployments")
        winner = sorted(candidates, key=lambda item: (-item.score, item.candidate_id))[
            0
        ]
        selected_weight = BOD_VALIDATION_GRIDS[method][int(winner.candidate_id)][
            "bsr_effective_weight"
        ]
        methods[method] = {
            "selection_mode": "validation_selected",
            "candidate_id": winner.candidate_id,
            "selected_weight": selected_weight,
            "source_config_hash": winner.source_config_hash,
            "source_run_id": winner.source_run_id,
            "scores": [[item.candidate_id, item.score] for item in candidates],
            "candidates": [asdict(item) for item in candidates],
        }
    lock: dict[str, Any] = {
        "schema_version": 1,
        "namespace": BOD_NAMESPACE,
        "benchmark": BOD_BENCHMARK,
        "protocol_hash": protocol_hash,
        "asset_manifest_hash": asset_manifest_hash,
        "validation_split_hash": split_hash,
        "deployment_identity": deployment,
        "candidate_grid": BOD_VALIDATION_GRIDS,
        "methods": methods,
    }
    lock["contract_hash"] = config_hash(lock)
    lock["lock_hash"] = config_hash(lock)
    validate_bod_selection_lock(lock)
    if lock_path is not None:
        atomic_json(lock_path, lock)
    return lock


def validate_bod_selection_lock(lock: dict[str, Any]) -> None:
    expected_lock_hash = config_hash(
        {key: value for key, value in lock.items() if key != "lock_hash"}
    )
    if lock.get("lock_hash") != expected_lock_hash:
        raise ValueError("BOD selection lock hash differs")
    contract_payload = {
        key: value
        for key, value in lock.items()
        if key not in {"contract_hash", "lock_hash"}
    }
    if lock.get("contract_hash") != config_hash(contract_payload):
        raise ValueError("BOD selection contract hash differs")
    if (
        lock.get("schema_version") != 1
        or lock.get("namespace") != BOD_NAMESPACE
        or lock.get("benchmark") != BOD_BENCHMARK
        or lock.get("protocol_hash") != BOD_BENCHMARK
        or lock.get("candidate_grid") != BOD_VALIDATION_GRIDS
    ):
        raise ValueError("BOD selection contract fields differ")
    _require_sha(lock.get("asset_manifest_hash"), "asset manifest")
    _require_sha(lock.get("validation_split_hash"), "validation split")
    deployment = lock.get("deployment_identity")
    _deployment_key(deployment)
    methods = lock.get("methods")
    if not isinstance(methods, dict) or set(methods) != set(BOD_METHODS):
        raise ValueError("BOD selection methods differ")
    for method in BOD_METHODS:
        entry = methods[method]
        candidates = entry.get("candidates")
        if not isinstance(candidates, list) or len(candidates) != 4:
            raise ValueError(f"candidate evidence is incomplete for {method}")
        records = [BodCandidateRecord(**candidate) for candidate in candidates]
        if {record.candidate_id for record in records} != {"0", "1", "2", "3"}:
            raise ValueError(f"candidate evidence IDs differ for {method}")
        for record in records:
            if record.method != method or not math.isfinite(record.score):
                raise ValueError(f"candidate evidence is invalid for {method}")
            _require_sha(record.source_config_hash, "source config")
            if not record.source_run_id:
                raise ValueError(f"candidate source run is missing for {method}")
        winner = sorted(records, key=lambda item: (-item.score, item.candidate_id))[0]
        expected_weight = BOD_VALIDATION_GRIDS[method][int(winner.candidate_id)][
            "bsr_effective_weight"
        ]
        if (
            entry.get("candidate_id") != winner.candidate_id
            or entry.get("selected_weight") != expected_weight
            or entry.get("source_config_hash") != winner.source_config_hash
            or entry.get("source_run_id") != winner.source_run_id
            or entry.get("scores")
            != [[item.candidate_id, item.score] for item in records]
        ):
            raise ValueError(f"candidate winner evidence differs for {method}")
        if any(
            record.deployment_identity != deployment
            or record.split_hash != lock["validation_split_hash"]
            for record in records
        ):
            raise ValueError(f"candidate contract differs for {method}")


def selected_bod_weights(lock: dict[str, Any]) -> dict[str, float]:
    validate_bod_selection_lock(lock)
    return {
        method: float(lock["methods"][method]["selected_weight"])
        for method in BOD_METHODS
    }


def apply_bod_selection_lock(
    cells: tuple[ExperimentCell, ...], lock: dict[str, Any]
) -> tuple[ExperimentCell, ...]:
    weights = selected_bod_weights(lock)
    deployment = lock["deployment_identity"]
    result = []
    for cell in cells:
        overrides = cell.overrides + (
            f"method.bsr_effective_weight={weights[cell.method]}",
            f"experiment.selection_lock_hash={lock['lock_hash']}",
            f"experiment.asset_manifest_hash={lock['asset_manifest_hash']}",
            f"experiment.deployment_commit={deployment['commit_sha']}",
            f"experiment.deployment_tree={deployment['tree_sha']}",
            f"experiment.deployment_archive_sha256={deployment['archive_sha256']}",
        )
        result.append(replace(cell, overrides=overrides))
    return tuple(result)


def _require_sha(value: Any, label: str) -> None:
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"BOD {label} hash is invalid")
    try:
        int(value, 16)
    except ValueError as exc:
        raise ValueError(f"BOD {label} hash is invalid") from exc


def _deployment_key(identity: Any) -> tuple[str, str, str]:
    if not isinstance(identity, dict):
        raise ValueError("BOD deployment identity is invalid")
    commit = identity.get("commit_sha")
    tree = identity.get("tree_sha")
    archive = identity.get("archive_sha256")
    for value, length in ((commit, 40), (tree, 40), (archive, 64)):
        if not isinstance(value, str) or len(value) != length:
            raise ValueError("BOD deployment identity is invalid")
        try:
            int(value, 16)
        except ValueError as exc:
            raise ValueError("BOD deployment identity is invalid") from exc
    return cast(str, commit), cast(str, tree), cast(str, archive)
