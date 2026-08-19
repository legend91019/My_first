from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from sfor_cl.methods.base import NoOpStrategy
from sfor_cl.models.adapters import iter_peft_lora_handles
from sfor_cl.subspaces.projectors import project_right
from sfor_cl.subspaces.statistics import wrp_update


@dataclass(slots=True)
class SforLayerState:
    core: NDArray[np.float32]
    b_after_task_one: NDArray[np.floating] | None = None
    a_before_step: NDArray[np.floating] | None = None

    def project_a_gradient(
        self, gradient: NDArray[np.floating], projector: NDArray[np.floating]
    ) -> NDArray[np.float32]:
        return project_right(gradient, projector)

    def protect_step(
        self, raw_a: NDArray[np.floating], projector: NDArray[np.floating]
    ) -> NDArray[np.floating]:
        if self.a_before_step is None:
            raise RuntimeError("capture A immediately before optimizer.step first")
        return wrp_update(self.a_before_step, raw_a, projector)

    def assert_frozen_b(self, current: NDArray[np.floating]) -> None:
        if self.b_after_task_one is None:
            self.b_after_task_one = current.copy()
        elif not np.array_equal(self.b_after_task_one, current):
            raise RuntimeError("SFOR B changed after Task 1")


class SforStrategy(NoOpStrategy):
    protects_b = True
    projects_a = True
    applies_wrp = True
    bounded_growth = False

    def __init__(
        self,
        wrp: bool = True,
        tau: float = 0.93,
        k_min: int = 4,
        max_k: int = 20,
        freeze_b: bool = True,
        gradient_projection: bool = True,
    ) -> None:
        self.wrp = wrp
        self.tau = tau
        self.k_min = k_min
        self.max_k = max_k
        self.freeze_b = freeze_b
        self.gradient_projection = gradient_projection
        self._a_before: dict[str, Any] = {}
        self._frozen_b: dict[str, Any] = {}
        self.last_wrp_violations: dict[str, tuple[float, float]] = {}

    def _handles(self, context: Any) -> list[Any]:
        model = getattr(context, "model", None)
        if model is None:
            return []
        return list(iter_peft_lora_handles(model))

    def _projector(self, context: Any, name: str, parameter: Any) -> Any:
        import torch

        projectors = context.method_data.get("projectors", {})
        if name not in projectors:
            raise RuntimeError(f"missing historical projector for {name}")
        return projectors[name].to(device=parameter.device, dtype=torch.float32)

    def on_sequence_start(self, context: Any) -> None:
        del context

    def before_task(self, context: Any) -> None:
        task_index = context.task_index
        handles = self._handles(context)
        collector = context.method_data.get("feature_collector")
        if collector is not None:
            collector.attach(handles)
        for handle in handles:
            handle.set_trainable(True, task_index == 0 or not self.freeze_b)

    def augment_loss(self, loss: Any, context: Any) -> Any:
        del context
        return loss

    def project_gradients(self, context: Any) -> None:
        if context.task_index == 0:
            return
        if not self.freeze_b or not self.gradient_projection:
            return
        for handle in self._handles(context):
            if handle.a.grad is None:
                continue
            projector = self._projector(context, handle.name, handle.a)
            projected = handle.a.grad.float() @ projector
            handle.a.grad.copy_(projected.to(handle.a.grad.dtype))

    def before_optimizer_step(self, context: Any) -> None:
        if context.task_index == 0 or not self.wrp:
            return
        self._a_before = {
            handle.name: handle.a.detach().float().clone()
            for handle in self._handles(context)
        }

    def after_optimizer_step(self, context: Any) -> None:
        if context.task_index == 0 or not self.wrp:
            return
        import torch

        with torch.no_grad():
            for handle in self._handles(context):
                before = self._a_before[handle.name]
                projector = self._projector(context, handle.name, handle.a)
                raw = handle.a.detach().float()
                blocked = (
                    torch.eye(
                        projector.shape[0],
                        device=projector.device,
                        dtype=projector.dtype,
                    )
                    - projector
                )
                pre_violation = torch.linalg.vector_norm((raw - before) @ blocked)
                safe = before + (raw - before) @ projector
                post_violation = torch.linalg.vector_norm((safe - before) @ blocked)
                handle.a.copy_(safe.to(handle.a.dtype))
                self.last_wrp_violations[handle.name] = (
                    float(pre_violation.item()),
                    float(post_violation.item()),
                )

    def after_task(self, context: Any) -> None:
        task_index = context.task_index
        method_data = context.method_data
        collector = method_data.get("feature_collector")
        if collector is not None:
            collector.remove_hooks()
            method_data["projectors"] = collector.projectors(
                self.tau, self.k_min, self.max_k
            )
        for handle in self._handles(context):
            if task_index == 0:
                self._frozen_b[handle.name] = handle.b.detach().cpu().clone()
            elif self.freeze_b and not handle.b.detach().cpu().equal(
                self._frozen_b[handle.name]
            ):
                raise RuntimeError(f"SFOR B changed after Task 1 in {handle.name}")

    def state_dict(self) -> dict[str, Any]:
        return {
            "wrp": self.wrp,
            "tau": self.tau,
            "k_min": self.k_min,
            "max_k": self.max_k,
            "freeze_b": self.freeze_b,
            "gradient_projection": self.gradient_projection,
            "frozen_b": self._frozen_b,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.wrp = bool(state["wrp"])
        self.tau = float(state.get("tau", self.tau))
        self.k_min = int(state.get("k_min", self.k_min))
        self.max_k = int(state.get("max_k", self.max_k))
        self.freeze_b = bool(state.get("freeze_b", self.freeze_b))
        self.gradient_projection = bool(
            state.get("gradient_projection", self.gradient_projection)
        )
        self._frozen_b = dict(state.get("frozen_b", {}))
