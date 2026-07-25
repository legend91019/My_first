import numpy as np
from numpy.typing import NDArray


def _finite_matrix(value: NDArray[np.floating], name: str) -> NDArray[np.float64]:
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.ndim != 2 or not np.isfinite(matrix).all():
        raise ValueError(f"{name} must be a finite matrix")
    return matrix


def gauge_normalize(
    a: NDArray[np.floating], b: NDArray[np.floating]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    factor_a = _finite_matrix(a, "A")
    factor_b = _finite_matrix(b, "B")
    if factor_b.shape[1] != factor_a.shape[0]:
        raise ValueError("B and A inner dimensions must match")
    norm_a = float(np.linalg.norm(factor_a))
    norm_b = float(np.linalg.norm(factor_b))
    if norm_a == 0.0 or norm_b == 0.0:
        raise ValueError("gauge normalization requires non-zero factors")
    scale = np.sqrt(norm_a / norm_b)
    return factor_a / scale, factor_b * scale


def low_rank_map_norm(
    a: NDArray[np.floating], b: NDArray[np.floating], scaling: float = 1.0
) -> float:
    factor_a = _finite_matrix(a, "A")
    factor_b = _finite_matrix(b, "B")
    if factor_b.shape[1] != factor_a.shape[0]:
        raise ValueError("B and A inner dimensions must match")
    gram_a = factor_a @ factor_a.T
    gram_b = (factor_b * scaling).T @ (factor_b * scaling)
    squared = float(np.sum(gram_a * gram_b.T))
    return float(np.sqrt(max(squared, 0.0)))


def low_rank_delta_norm(
    a: NDArray[np.floating],
    b: NDArray[np.floating],
    previous_a: NDArray[np.floating],
    previous_b: NDArray[np.floating],
    scaling: float = 1.0,
    previous_scaling: float = 1.0,
) -> float:
    current_a = _finite_matrix(a, "A")
    current_b = _finite_matrix(b, "B")
    old_a = _finite_matrix(previous_a, "previous A")
    old_b = _finite_matrix(previous_b, "previous B")
    if current_b.shape[0] != old_b.shape[0] or current_a.shape[1] != old_a.shape[1]:
        raise ValueError("current and previous LoRA maps must share output/input sizes")
    left = np.concatenate(
        (current_b * scaling, -old_b * previous_scaling), axis=1
    )
    right = np.concatenate((current_a, old_a), axis=0)
    return low_rank_map_norm(right, left)


def logits_kl(
    reference_logits: NDArray[np.floating],
    current_logits: NDArray[np.floating],
) -> float:
    reference = np.asarray(reference_logits, dtype=np.float64)
    current = np.asarray(current_logits, dtype=np.float64)
    if reference.shape != current.shape or reference.ndim < 1:
        raise ValueError("logit arrays must share a non-empty shape")
    if not np.isfinite(reference).all() or not np.isfinite(current).all():
        raise ValueError("logits must be finite")
    reference -= np.max(reference, axis=-1, keepdims=True)
    current -= np.max(current, axis=-1, keepdims=True)
    reference_probability = np.exp(reference)
    current_probability = np.exp(current)
    reference_probability /= np.sum(reference_probability, axis=-1, keepdims=True)
    current_probability /= np.sum(current_probability, axis=-1, keepdims=True)
    epsilon = np.finfo(np.float64).eps
    terms = reference_probability * (
        np.log(reference_probability + epsilon) - np.log(current_probability + epsilon)
    )
    return float(np.mean(np.sum(terms, axis=-1)))


def projection_energy_ratio(
    update: NDArray[np.floating], basis: NDArray[np.floating]
) -> float:
    matrix = _finite_matrix(update, "update")
    subspace = _finite_matrix(basis, "basis")
    if matrix.shape[1] != subspace.shape[0]:
        raise ValueError("update and basis dimensions are incompatible")
    denominator = float(np.square(matrix).sum())
    if denominator == 0.0:
        return 0.0
    projected = matrix @ subspace
    return float(np.square(projected).sum() / denominator)


def diagonal_fisher_quadratic(
    update: NDArray[np.floating], fisher_diagonal: NDArray[np.floating]
) -> float:
    delta = np.asarray(update, dtype=np.float64)
    fisher = np.asarray(fisher_diagonal, dtype=np.float64)
    if delta.shape != fisher.shape or not np.isfinite(delta).all():
        raise ValueError("update and Fisher diagonal must share a finite shape")
    if not np.isfinite(fisher).all() or np.any(fisher < 0):
        raise ValueError("Fisher diagonal must be finite and non-negative")
    return float(np.sum(fisher * np.square(delta)))
