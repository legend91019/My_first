from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class SequenceSummary:
    aa: float
    bwt: float
    fm: float
    forgetting_per_task: tuple[float, ...]


def sequence_summary(matrix: NDArray[np.floating]) -> SequenceSummary:
    scores = np.asarray(matrix, dtype=np.float64)
    if scores.ndim != 2 or scores.shape[0] != scores.shape[1] or scores.shape[0] == 0:
        raise ValueError("score matrix must be non-empty and square")
    size = scores.shape[0]
    if any(
        np.isfinite(scores[row, column])
        for row in range(size)
        for column in range(row + 1, size)
    ):
        raise ValueError("future task scores must be missing")
    learned = scores[np.tril_indices(size)]
    if not np.isfinite(learned).all():
        raise ValueError("learned-task scores must be finite")
    final = scores[-1]
    aa = float(np.mean(final))
    if size == 1:
        return SequenceSummary(aa, 0.0, 0.0, ())
    bwt = float(
        np.mean([final[index] - scores[index, index] for index in range(size - 1)])
    )
    forgetting = tuple(
        float(np.max(scores[index : size - 1, index]) - final[index])
        for index in range(size - 1)
    )
    return SequenceSummary(aa, bwt, float(np.mean(forgetting)), forgetting)


def representation_drift_similarity(
    task_one_features: NDArray[np.floating], final_features: NDArray[np.floating]
) -> float:
    first = np.asarray(task_one_features, dtype=np.float64)
    final = np.asarray(final_features, dtype=np.float64)
    if first.shape != final.shape or first.ndim != 2:
        raise ValueError("paired representation arrays must share a 2D shape")
    denominator = np.linalg.norm(first, axis=1) * np.linalg.norm(final, axis=1)
    if np.any(denominator == 0):
        raise ValueError("zero-norm feature cannot define cosine similarity")
    return float(np.mean(np.sum(first * final, axis=1) / denominator))
