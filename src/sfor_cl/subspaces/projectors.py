from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

FloatArray: TypeAlias = NDArray[np.floating[Any]]


def _finite_matrix(value: FloatArray, name: str) -> NDArray[np.float32]:
    matrix = np.asarray(value, dtype=np.float32)
    if matrix.ndim != 2:
        raise ValueError(f"{name} must be a matrix")
    if not np.isfinite(matrix).all():
        raise ValueError(f"{name} contains NaN or Inf")
    return matrix


def null_projector(core: FloatArray) -> NDArray[np.float32]:
    matrix = _finite_matrix(core, "core")
    dimension = matrix.shape[0]
    if matrix.shape[1] == 0:
        return np.eye(dimension, dtype=np.float32)
    left, singular, _ = np.linalg.svd(matrix, full_matrices=False)
    tolerance = np.finfo(np.float32).eps * max(matrix.shape) * singular[0]
    basis = left[:, singular > tolerance]
    projector = np.eye(dimension, dtype=np.float32) - basis @ basis.T
    return ((projector + projector.T) * 0.5).astype(np.float32)


def project_right(matrix: FloatArray, projector: FloatArray) -> NDArray[np.float32]:
    value = _finite_matrix(matrix, "matrix")
    projection = _finite_matrix(projector, "projector")
    if (
        projection.shape[0] != projection.shape[1]
        or value.shape[1] != projection.shape[0]
    ):
        raise ValueError("matrix and projector dimensions are incompatible")
    return value @ projection


def energy_rank(
    singular_values: FloatArray,
    tau: float,
    k_min: int,
    max_k: int,
) -> int:
    values = np.asarray(singular_values, dtype=np.float64).reshape(-1)
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("singular values must be finite and non-negative")
    if not 0.0 < tau <= 1.0:
        raise ValueError("tau must be in (0, 1]")
    if k_min <= 0 or max_k < k_min:
        raise ValueError("require 0 < k_min <= max_k")
    if values.size == 0 or float(np.square(values).sum()) == 0.0:
        return min(k_min, max_k)
    cumulative = np.cumsum(np.square(values, dtype=np.float64))
    requested = int(np.searchsorted(cumulative, tau * cumulative[-1], side="left")) + 1
    return int(max(k_min, min(requested, max_k, values.size)))
