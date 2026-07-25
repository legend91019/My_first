from typing import Any

import numpy as np
from numpy.typing import NDArray

from sfor_cl.methods.base import NoOpStrategy


def adaptive_retained_rank(
    full_rank: int,
    normalized_importance: float,
    minimum_retention_ratio: float,
    target_retention_ratio: float,
) -> int:
    if full_rank <= 0:
        raise ValueError("full rank must be positive")
    if not 0.0 <= minimum_retention_ratio <= target_retention_ratio <= 1.0:
        raise ValueError("retention ratios must satisfy 0 <= mrr <= trr <= 1")
    ratio = minimum_retention_ratio + normalized_importance * (
        target_retention_ratio - minimum_retention_ratio
    )
    ratio = min(target_retention_ratio, max(minimum_retention_ratio, ratio))
    return max(1, min(full_rank, int(round(full_rank * ratio))))


def project_matrix_gradient(
    gradient: NDArray[np.floating],
    u_high: NDArray[np.floating],
    v_high: NDArray[np.floating],
) -> NDArray[np.float32]:
    value = np.asarray(gradient, dtype=np.float32)
    left = np.asarray(u_high, dtype=np.float32)
    right = np.asarray(v_high, dtype=np.float32)
    if value.ndim != 2 or left.ndim != 2 or right.ndim != 2:
        raise ValueError("gradient and SVD bases must be matrices")
    if value.shape != (left.shape[0], right.shape[0]):
        raise ValueError("gradient and SVD basis dimensions are incompatible")
    protected = left @ ((left.T @ value @ right) @ right.T)
    return (value - protected).astype(np.float32)


class _ImportanceAccumulator:
    def __init__(self, sample_budget: int) -> None:
        self.sample_budget = sample_budget
        self.totals: dict[str, float] = {}
        self.counts: dict[str, int] = {}
        self.hooks: list[Any] = []

    def attach(self, modules: list[tuple[str, Any]]) -> None:
        import torch

        self.remove()
        self.totals = {name: 0.0 for name, _ in modules}
        self.counts = {name: 0 for name, _ in modules}
        for name, module in modules:

            def capture(
                layer: Any,
                inputs: tuple[Any, ...],
                output: Any,
                layer_name: str = name,
            ) -> None:
                del layer
                remaining = self.sample_budget - self.counts[layer_name]
                if remaining <= 0 or not inputs or not hasattr(output, "shape"):
                    return
                source = inputs[0].detach().reshape(-1, inputs[0].shape[-1])
                target = output.detach().reshape(-1, output.shape[-1])
                count = min(remaining, source.shape[0], target.shape[0])
                width = min(source.shape[1], target.shape[1])
                similarity = torch.nn.functional.cosine_similarity(
                    source[:count, :width].float(),
                    target[:count, :width].float(),
                    dim=-1,
                )
                self.totals[layer_name] += float(similarity.sum().item())
                self.counts[layer_name] += count

            self.hooks.append(module.register_forward_hook(capture))

    def normalized(self) -> dict[str, float]:
        raw = {
            name: max(self.totals[name] / count, 0.0)
            for name, count in self.counts.items()
            if count > 0
        }
        if not raw:
            raise RuntimeError("Adaptive SVD captured no layer activations")
        mean = sum(raw.values()) / len(raw)
        if mean <= np.finfo(np.float32).eps:
            return {name: 1.0 for name in raw}
        return {name: value / mean for name, value in raw.items()}

    def remove(self) -> None:
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()


class AdaptiveSvdFtStrategy(NoOpStrategy):
    """Paper-faithful Adaptive SVD constrained full fine-tuning baseline."""

    adaptation = "full"
    execution_mode = "sequential"

    def __init__(
        self,
        minimum_retention_ratio: float = 0.1,
        target_retention_ratio: float = 0.8,
        sample_budget: int = 128,
        target_modules: tuple[str, ...] = (
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ),
    ) -> None:
        self.minimum_retention_ratio = minimum_retention_ratio
        self.target_retention_ratio = target_retention_ratio
        self.target_modules = target_modules
        self.importance: dict[str, float] = {}
        self.bases: dict[str, tuple[Any, Any]] = {}
        self._collector = _ImportanceAccumulator(sample_budget)

    def _modules(self, model: Any) -> list[tuple[str, Any]]:
        return [
            (name, module)
            for name, module in model.named_modules()
            if name.endswith(self.target_modules)
            and hasattr(module, "weight")
            and module.weight.ndim == 2
        ]

    def before_task(self, context: Any) -> None:
        modules = self._modules(context.model)
        if not modules:
            raise RuntimeError("Adaptive SVD found no target projection matrices")
        self._collector.remove()
        self.bases = {}
        if context.task_index > 0:
            import torch

            with torch.no_grad():
                for name, module in modules:
                    weight = module.weight.detach()
                    u, _, vh = torch.linalg.svd(weight.float(), full_matrices=False)
                    full_rank = min(weight.shape)
                    retained = adaptive_retained_rank(
                        full_rank,
                        self.importance.get(name, 1.0),
                        self.minimum_retention_ratio,
                        self.target_retention_ratio,
                    )
                    self.bases[name] = (
                        u[:, :retained].to(device=weight.device, dtype=weight.dtype),
                        vh[:retained].T.to(device=weight.device, dtype=weight.dtype),
                    )
        self._collector.attach(modules)

    def project_gradients(self, context: Any) -> None:
        if context.task_index == 0:
            return
        import torch

        with torch.no_grad():
            for name, module in self._modules(context.model):
                if module.weight.grad is None:
                    continue
                u_high, v_high = self.bases[name]
                gradient = module.weight.grad.float()
                u = u_high.float()
                v = v_high.float()
                protected = u @ ((u.T @ gradient @ v) @ v.T)
                module.weight.grad.copy_(
                    (gradient - protected).to(module.weight.grad.dtype)
                )

    def after_task(self, context: Any) -> None:
        del context
        self.importance = self._collector.normalized()
        self._collector.remove()

    def state_dict(self) -> dict[str, Any]:
        return {
            "minimum_retention_ratio": self.minimum_retention_ratio,
            "target_retention_ratio": self.target_retention_ratio,
            "target_modules": self.target_modules,
            "importance": self.importance,
            "bases": self.bases,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.minimum_retention_ratio = float(state["minimum_retention_ratio"])
        self.target_retention_ratio = float(state["target_retention_ratio"])
        self.target_modules = tuple(state["target_modules"])
        self.importance = dict(state["importance"])
        self.bases = dict(state["bases"])
