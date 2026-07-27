from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

Mode = Literal["remove", "retain"]


@dataclass(frozen=True, slots=True)
class DualGpmLayerState:
    basis: NDArray[np.float32]
    mode: Mode

    def __post_init__(self) -> None:
        basis = np.asarray(self.basis, dtype=np.float32)
        if basis.ndim != 2 or not np.isfinite(basis).all():
            raise ValueError("DualGPM basis must be a finite matrix")
        if self.mode not in {"remove", "retain"}:
            raise ValueError("DualGPM mode must be remove or retain")
        _check_orthogonality(basis)
        object.__setattr__(self, "basis", basis)


def route_dual_gpm(
    state: DualGpmLayerState | None, features: NDArray[np.floating]
) -> NDArray[np.float64]:
    matrix = _features(features)
    if state is None:
        return matrix
    if matrix.shape[1] != state.basis.shape[0]:
        raise ValueError("DualGPM feature and basis dimensions do not match")
    projector = state.basis.astype(np.float64) @ state.basis.astype(np.float64).T
    if state.mode == "remove":
        return matrix - matrix @ projector
    return matrix @ projector


def update_dual_gpm(
    state: DualGpmLayerState | None,
    features: NDArray[np.floating],
    threshold: float,
) -> DualGpmLayerState:
    if not 0.0 < threshold <= 1.0:
        raise ValueError("DualGPM threshold must be in (0, 1]")
    matrix = _features(features)
    total_energy = float(np.square(matrix).sum())
    if total_energy == 0.0:
        raise ValueError("DualGPM features have zero energy")
    dimension = matrix.shape[1]
    if state is None:
        state = DualGpmLayerState(
            np.empty((dimension, 0), dtype=np.float32), "remove"
        )
    if state.basis.shape[0] != dimension:
        raise ValueError("DualGPM feature dimension changed")

    routed = route_dual_gpm(state, matrix)
    routed_energy = float(np.square(routed).sum())
    protected_energy = max(0.0, total_energy - routed_energy)
    selected = _directions_needed(
        routed, protected_energy, total_energy, threshold
    )

    basis = state.basis.astype(np.float64)
    mode: Mode = state.mode
    if mode == "remove":
        if selected.shape[1]:
            basis = _orthonormalize(np.concatenate((basis, selected), axis=1))
        if basis.shape[1] > dimension // 2:
            basis = _orthogonal_complement(basis)
            mode = "retain"
    elif selected.shape[1]:
        candidate = basis - selected @ (selected.T @ basis)
        basis = _orthonormalize(candidate)

    result = DualGpmLayerState(basis.astype(np.float32), mode)
    _check_orthogonality(result.basis)
    return result


class DualGpmBank:
    def __init__(
        self, states: dict[str, DualGpmLayerState] | None = None
    ) -> None:
        self.states = dict(states or {})

    def route_current(
        self, features: dict[str, NDArray[np.floating]], rank: int
    ) -> dict[str, NDArray[np.float32]]:
        if rank <= 0:
            raise ValueError("routed rank must be positive")
        routed: dict[str, NDArray[np.float32]] = {}
        for name, matrix in features.items():
            value = route_dual_gpm(self.states.get(name), matrix)
            if np.linalg.matrix_rank(value) < rank:
                raise RuntimeError(f"{name} routed features cannot supply rank {rank}")
            routed[name] = value.astype(np.float32)
        return routed

    def update(
        self, features: dict[str, NDArray[np.floating]], threshold: float
    ) -> None:
        for name, matrix in features.items():
            self.states[name] = update_dual_gpm(
                self.states.get(name), matrix, threshold
            )

    def state_dict(self) -> dict[str, dict[str, Any]]:
        return {
            name: {"basis": state.basis, "mode": state.mode}
            for name, state in self.states.items()
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, dict[str, Any]]) -> "DualGpmBank":
        return cls(
            {
                name: DualGpmLayerState(
                    np.asarray(item["basis"], dtype=np.float32), item["mode"]
                )
                for name, item in state.items()
            }
        )


def _features(value: NDArray[np.floating]) -> NDArray[np.float64]:
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError("DualGPM features must be a non-empty matrix")
    if not np.isfinite(matrix).all():
        raise ValueError("DualGPM features contain NaN or Inf")
    return matrix


def _directions_needed(
    routed: NDArray[np.float64],
    protected_energy: float,
    total_energy: float,
    threshold: float,
) -> NDArray[np.float64]:
    target = threshold * total_energy - protected_energy
    if target <= np.finfo(np.float64).eps * total_energy:
        return np.empty((routed.shape[1], 0), dtype=np.float64)
    _, singular, right = np.linalg.svd(routed, full_matrices=False)
    energy = np.cumsum(np.square(singular))
    if energy.size == 0 or energy[-1] + protected_energy < threshold * total_energy:
        raise RuntimeError("DualGPM routed energy cannot meet threshold")
    count = int(np.searchsorted(energy, target, side="left")) + 1
    return right[:count].T


def _orthonormalize(matrix: NDArray[np.float64]) -> NDArray[np.float64]:
    if matrix.shape[1] == 0:
        return np.empty((matrix.shape[0], 0), dtype=np.float64)
    left, singular, _ = np.linalg.svd(matrix, full_matrices=False)
    tolerance = np.finfo(np.float64).eps * max(matrix.shape) * singular[0]
    return left[:, singular > tolerance]


def _orthogonal_complement(basis: NDArray[np.float64]) -> NDArray[np.float64]:
    complete, _ = np.linalg.qr(basis, mode="complete")
    return complete[:, basis.shape[1] :]


def _check_orthogonality(basis: NDArray[np.floating]) -> None:
    if basis.shape[1] == 0:
        return
    gram = basis.astype(np.float64).T @ basis.astype(np.float64)
    error = float(np.max(np.abs(gram - np.eye(gram.shape[0]))))
    if not np.isfinite(error) or error >= 1e-4:
        raise ValueError(f"DualGPM basis orthogonality error {error:.6g}")
