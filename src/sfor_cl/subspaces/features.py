import math
import time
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
        self._attention_mask: Any | None = None
        self.last_projector_diagnostics: dict[str, Any] = {}

    def state_dict(self) -> dict[str, Any]:
        return {
            "sample_budget": self.sample_budget,
            "samples": {
                name: [chunk.detach().float().cpu().clone() for chunk in chunks]
                for name, chunks in self.samples.items()
            },
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("PyTorch is required to restore features") from exc
        sample_budget = int(state.get("sample_budget", 0))
        if sample_budget <= 0:
            raise ValueError("feature sample budget must be positive")
        raw_samples = state.get("samples", {})
        if not isinstance(raw_samples, dict):
            raise ValueError("feature collector samples must be a mapping")
        restored: dict[str, list[Any]] = {}
        for name, chunks in raw_samples.items():
            if not isinstance(name, str) or not isinstance(chunks, list):
                raise ValueError("feature collector samples have invalid structure")
            restored[name] = []
            for chunk in chunks:
                tensor = torch.as_tensor(chunk).detach().float().cpu().clone()
                if tensor.ndim != 2:
                    raise ValueError("checkpoint feature samples must be matrices")
                if not torch.isfinite(tensor).all():
                    raise ValueError(
                        f"checkpoint feature samples for {name} contain NaN or Inf"
                    )
                restored[name].append(tensor)
        self.remove_hooks()
        self.sample_budget = sample_budget
        self.samples = restored
        self._task_counts = {}
        self.last_projector_diagnostics = {}

    def set_attention_mask(self, mask: Any | None) -> None:
        if mask is None:
            self._attention_mask = None
            return
        if mask.ndim != 2:
            raise ValueError("attention mask must be a 2-D batch/sequence matrix")
        self._attention_mask = mask.detach()

    def capture(self, name: str, features: Any) -> None:
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("PyTorch is required to collect features") from exc
        if self._attention_mask is None:
            raise RuntimeError("set attention mask before collecting features")
        if features.ndim != 3 or tuple(features.shape[:2]) != tuple(
            self._attention_mask.shape
        ):
            raise ValueError(
                "feature and attention-mask batch/sequence dimensions must match"
            )
        remaining = self.sample_budget - self._task_counts.get(name, 0)
        if remaining <= 0:
            return
        flattened = features.detach().reshape(-1, features.shape[-1])
        active = self._attention_mask.to(flattened.device).reshape(-1).eq(1)
        values = flattened[active]
        if not torch.isfinite(values).all():
            raise ValueError(f"captured features for {name} contain NaN or Inf")
        values = values[:remaining]
        if values.shape[0] == 0:
            return
        self.samples.setdefault(name, []).append(values.float().cpu())
        self._task_counts[name] = self._task_counts.get(name, 0) + values.shape[0]

    def reached_budget(self, names: list[str]) -> bool:
        return all(
            self._task_counts.get(name, 0) >= self.sample_budget for name in names
        )

    def attach(self, handles: list[Any]) -> None:
        self.remove_hooks()
        self._task_counts = {handle.name: 0 for handle in handles}
        for handle in handles:
            self.samples.setdefault(handle.name, [])

            def capture(
                module: Any, inputs: tuple[Any, ...], name: str = handle.name
            ) -> None:
                del module
                if not inputs:
                    return
                self.capture(name, inputs[0])

            self._hooks.append(handle.layer.register_forward_pre_hook(capture))

    def remove_hooks(self) -> None:
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()
        self._attention_mask = None

    def projectors(self, tau: float, k_min: int, max_k: int) -> dict[str, Any]:
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "PyTorch is required to materialize feature projectors"
            ) from exc
        started = time.perf_counter()
        results: dict[str, Any] = {}
        shapes: dict[str, tuple[int, int]] = {}
        ranks: dict[str, int] = {}
        for name, chunks in self.samples.items():
            if not chunks:
                raise RuntimeError(f"no historical features captured for {name}")
            features = torch.cat(chunks, dim=0).numpy()
            subspace = adaptive_historical_subspace(features, tau, k_min, max_k)
            results[name] = torch.from_numpy(subspace.projector)
            shapes[name] = tuple(features.shape)
            ranks[name] = subspace.k_layer
        self.last_projector_diagnostics = {
            "count": len(results),
            "duration_seconds": time.perf_counter() - started,
            "shapes": shapes,
            "ranks": ranks,
            "peak_elements": max(
                (math.prod(shape) for shape in shapes.values()), default=0
            ),
        }
        return results
