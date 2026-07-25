from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from sfor_cl.subspaces.projectors import energy_rank


@dataclass(frozen=True, slots=True)
class HistoricalSubspace:
    core: NDArray[np.float32]
    projector: NDArray[np.float32]
    singular_values: NDArray[np.float32]
    k_layer: int


def adaptive_historical_subspace(
    features: NDArray[np.floating], tau: float, k_min: int, max_k: int
) -> HistoricalSubspace:
    matrix = np.asarray(features)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or not np.isfinite(matrix).all():
        raise ValueError("historical features must be a finite non-empty matrix")
    matrix_fp64 = matrix.astype(np.float64, copy=False)
    try:
        _, singular, right = np.linalg.svd(matrix_fp64, full_matrices=False)
    except np.linalg.LinAlgError as exc:
        raise RuntimeError(
            "historical feature SVD failed "
            f"for shape={matrix.shape}, max_abs={np.max(np.abs(matrix_fp64)):.6g}, "
            f"fro_norm={np.linalg.norm(matrix_fp64):.6g}"
        ) from exc
    k_layer = energy_rank(singular, tau, k_min, max_k)
    core_fp64 = right[:k_layer].T
    projector = np.eye(matrix.shape[1], dtype=np.float64) - core_fp64 @ core_fp64.T
    projector = (projector + projector.T) * 0.5
    if not np.isfinite(projector).all():
        raise RuntimeError("historical feature projector contains NaN or Inf")
    return HistoricalSubspace(
        core_fp64.astype(np.float32),
        projector.astype(np.float32),
        singular.astype(np.float32),
        k_layer,
    )


class HistoricalFeatureCollector:
    def __init__(self, sample_budget_per_layer: int = 256) -> None:
        if sample_budget_per_layer <= 0:
            raise ValueError("feature sample budget must be positive")
        self.sample_budget = sample_budget_per_layer
        self.samples: dict[str, list[Any]] = {}
        self._task_counts: dict[str, int] = {}
        self._hooks: list[Any] = []

    def attach(self, handles: list[Any]) -> None:
        self.remove_hooks()
        self._task_counts = {handle.name: 0 for handle in handles}
        for handle in handles:
            self.samples.setdefault(handle.name, [])

            def capture(
                module: Any, inputs: tuple[Any, ...], name: str = handle.name
            ) -> None:
                del module
                remaining = self.sample_budget - self._task_counts[name]
                if remaining <= 0 or not inputs:
                    return
                values = inputs[0].detach().reshape(-1, inputs[0].shape[-1])[:remaining]
                self.samples[name].append(values.float().cpu())
                self._task_counts[name] += values.shape[0]

            self._hooks.append(handle.layer.register_forward_pre_hook(capture))

    def remove_hooks(self) -> None:
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()

    def projectors(self, tau: float, k_min: int, max_k: int) -> dict[str, Any]:
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "PyTorch is required to materialize feature projectors"
            ) from exc
        results: dict[str, Any] = {}
        for name, chunks in self.samples.items():
            if not chunks:
                raise RuntimeError(f"no historical features captured for {name}")
            features = torch.cat(chunks, dim=0).numpy()
            subspace = adaptive_historical_subspace(features, tau, k_min, max_k)
            results[name] = torch.from_numpy(subspace.projector)
        return results
