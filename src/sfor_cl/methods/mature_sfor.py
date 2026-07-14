from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class RankEvent:
    rank_before: int
    requested_delta: int
    actual_delta: int
    rank_after: int
    max_rank: int


@dataclass(frozen=True, slots=True)
class ExpandedLoraPair:
    a: NDArray[np.float32]
    b: NDArray[np.float32]
    historical_rank: int
    event: RankEvent


def _orthogonal_columns(
    historical: NDArray[np.float32], count: int, seed: int
) -> NDArray[np.float32]:
    if count == 0:
        return np.empty((historical.shape[0], 0), dtype=np.float32)
    if historical.shape[1] + count > historical.shape[0]:
        raise ValueError("not enough output dimensions for orthogonal expansion")
    rng = np.random.default_rng(seed)
    candidate = rng.normal(size=(historical.shape[0], count)).astype(np.float32)
    if historical.shape[1]:
        old_basis, _ = np.linalg.qr(historical.astype(np.float32), mode="reduced")
        candidate -= old_basis @ (old_basis.T @ candidate)
    new_basis, triangular = np.linalg.qr(candidate, mode="reduced")
    if np.min(np.abs(np.diag(triangular))) <= np.finfo(np.float32).eps:
        raise ValueError("degenerate SOBE expansion candidate")
    return new_basis[:, :count].astype(np.float32)


def expand_lora_pair(
    a: NDArray[np.floating],
    b: NDArray[np.floating],
    requested_delta: int,
    max_rank: int,
    seed: int,
) -> ExpandedLoraPair:
    a_fp32 = np.asarray(a, dtype=np.float32)
    b_fp32 = np.asarray(b, dtype=np.float32)
    if a_fp32.ndim != 2 or b_fp32.ndim != 2 or b_fp32.shape[1] != a_fp32.shape[0]:
        raise ValueError("LoRA pair must have shapes A=(rank,in), B=(out,rank)")
    if requested_delta < 0 or max_rank < a_fp32.shape[0]:
        raise ValueError("invalid requested growth or rank cap")
    rank_before = a_fp32.shape[0]
    actual = min(requested_delta, max_rank - rank_before)
    new_b = _orthogonal_columns(b_fp32, actual, seed)
    expanded_b = np.concatenate((b_fp32, new_b), axis=1)
    expanded_a = np.concatenate(
        (a_fp32, np.zeros((actual, a_fp32.shape[1]), dtype=np.float32)), axis=0
    )
    event = RankEvent(rank_before, requested_delta, actual, rank_before + actual, max_rank)
    return ExpandedLoraPair(expanded_a, expanded_b, rank_before, event)


def historical_b_gradient_mask(
    gradient: NDArray[np.floating], historical_rank: int
) -> NDArray[np.float32]:
    masked = np.asarray(gradient, dtype=np.float32).copy()
    if not 0 <= historical_rank <= masked.shape[1]:
        raise ValueError("historical rank is outside the B gradient")
    masked[:, :historical_rank] = 0.0
    return masked


def rank_trajectory(
    initial_rank: int, requested_delta: int, max_rank: int, transitions: int
) -> tuple[int, ...]:
    ranks = [initial_rank]
    for _ in range(transitions):
        ranks.append(min(max_rank, ranks[-1] + requested_delta))
    return tuple(ranks)
