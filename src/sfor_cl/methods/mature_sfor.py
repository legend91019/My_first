from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from sfor_cl.methods.sfor import SforStrategy
from sfor_cl.models.adapters import expand_peft_rank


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
    event = RankEvent(
        rank_before, requested_delta, actual, rank_before + actual, max_rank
    )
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


class MatureSforStrategy(SforStrategy):
    bounded_growth = True

    def __init__(
        self,
        max_rank: int = 13,
        expansion_step: int = 1,
        wrp: bool = True,
        tau: float = 0.93,
        k_min: int = 4,
        max_k: int = 20,
    ) -> None:
        super().__init__(wrp=wrp, tau=tau, k_min=k_min, max_k=max_k)
        self.max_rank = max_rank
        self.expansion_step = expansion_step
        self.rank_events: list[dict[str, int | str]] = []
        self._gradient_hooks: list[Any] = []

    def before_task(self, context: Any) -> None:
        import torch

        task_index = context.task_index
        if task_index == 0:
            super().before_task(context)
            return
        collector = context.method_data.get("feature_collector")
        if collector is not None:
            collector.remove_hooks()
        self._gradient_hooks.clear()
        for layer_index, handle in enumerate(self._handles(context)):
            before, actual, after = expand_peft_rank(
                handle,
                self.expansion_step,
                self.max_rank,
                seed=10_000 * task_index + layer_index,
            )
            historical_rank = before
            hook = handle.b.register_hook(
                lambda gradient, rank=historical_rank: gradient.index_fill(
                    1, gradient.new_tensor(range(rank), dtype=torch.long), 0
                )
            )
            self._gradient_hooks.append(hook)
            handle.set_trainable(True, actual > 0)
            self.rank_events.append(
                {
                    "layer": handle.name,
                    "rank_before": before,
                    "requested_delta": self.expansion_step,
                    "actual_delta": actual,
                    "rank_after": after,
                    "max_rank": self.max_rank,
                }
            )
        if collector is not None:
            collector.attach(self._handles(context))

    def after_task(self, context: Any) -> None:
        method_data = context.method_data
        collector = method_data.get("feature_collector")
        if collector is not None:
            collector.remove_hooks()
            method_data["projectors"] = collector.projectors(
                self.tau, self.k_min, self.max_k
            )
        if context.task_index == 0:
            for handle in self._handles(context):
                self._frozen_b[handle.name] = handle.b.detach().cpu().clone()
            return
        for hook in self._gradient_hooks:
            hook.remove()
        for handle in self._handles(context):
            handle.set_trainable(True, False)

    def state_dict(self) -> dict[str, object]:
        return {
            **super().state_dict(),
            "max_rank": self.max_rank,
            "expansion_step": self.expansion_step,
            "rank_events": self.rank_events,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        super().load_state_dict(state)
        self.max_rank = int(state["max_rank"])
        self.expansion_step = int(state["expansion_step"])
        self.rank_events = [dict(event) for event in state.get("rank_events", [])]
