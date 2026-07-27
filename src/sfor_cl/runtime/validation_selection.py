import random
from dataclasses import dataclass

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
    {"seq_lora", "replay_5pct", "projected_lora", "sd_lora"}
)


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
