from collections.abc import Iterable
from typing import Any, Literal

import torch

from sfor_cl.models.adapters import iter_peft_lora_handles


def _validate_projector(projector: Any, dimension: int) -> None:
    if (
        projector.ndim != 2
        or projector.shape[0] != projector.shape[1]
        or projector.shape[0] != dimension
    ):
        raise ValueError("WRP projector has incompatible dimensions")
    if not projector.isfinite().all():
        raise FloatingPointError("WRP projector is non-finite")
    if not torch.allclose(projector, projector.T, atol=1e-4, rtol=1e-4):
        raise ValueError("WRP projector must be symmetric")
    if not torch.allclose(projector @ projector, projector, atol=1e-4, rtol=1e-4):
        raise ValueError("WRP projector must be idempotent")


def wrp_tensor(
    before: Any,
    raw: Any,
    safe_projector: Any,
    *,
    validate_projector: bool = True,
) -> tuple[Any, Any, Any]:
    if before.shape != raw.shape or before.ndim != 2:
        raise ValueError("WRP A tensors must be equally shaped matrices")
    projector = safe_projector.float()
    if validate_projector:
        _validate_projector(projector, raw.shape[1])
    delta = raw.float() - before.float()
    repaired = before.float() + delta @ projector
    blocked_delta = delta - delta @ projector
    repaired_delta = repaired - before.float()
    blocked_repaired_delta = repaired_delta - repaired_delta @ projector
    pre = torch.linalg.vector_norm(blocked_delta)
    post = torch.linalg.vector_norm(blocked_repaired_delta)
    if not all(torch.isfinite(value) for value in (pre, post)):
        raise FloatingPointError("WRP violation is non-finite")
    return repaired.to(raw.dtype), pre, post


def wrp_tensor_from_core(
    before: Any,
    raw: Any,
    historical_core: Any,
    *,
    validate_core: bool = True,
) -> tuple[Any, Any, Any]:
    """Apply WRP using an orthonormal historical basis without a d-by-d projector."""
    if before.shape != raw.shape or before.ndim != 2:
        raise ValueError("WRP A tensors must be equally shaped matrices")
    core = historical_core.float()
    if core.ndim != 2 or core.shape[0] != raw.shape[1]:
        raise ValueError("WRP historical core has incompatible dimensions")
    if validate_core:
        if not core.isfinite().all():
            raise FloatingPointError("WRP historical core is non-finite")
        gram = core.T @ core
        if not torch.allclose(
            gram,
            torch.eye(core.shape[1], device=core.device, dtype=core.dtype),
            atol=1e-4,
            rtol=1e-4,
        ):
            raise ValueError("WRP historical core must be orthonormal")
    delta = raw.float() - before.float()
    blocked_delta = (delta @ core) @ core.T
    repaired_delta = delta - blocked_delta
    repaired = before.float() + repaired_delta
    post = torch.linalg.vector_norm((repaired_delta @ core) @ core.T)
    pre = torch.linalg.vector_norm(blocked_delta)
    if not all(torch.isfinite(value) for value in (pre, post)):
        raise FloatingPointError("WRP violation is non-finite")
    return repaired.to(raw.dtype), pre, post


class BsrStrategy:
    protects_b = True
    projects_a = True
    applies_wrp = True
    bounded_growth = False
    execution_mode = "bilinear_safe_repair"

    def __init__(
        self,
        host: Any,
        mode: Literal["shared", "task_block"],
        *,
        tau: float = 0.93,
        k_min: int = 4,
        max_k: int = 20,
        apply_wrp: bool = True,
        project_a_gradients: bool = True,
        retract_initialization: bool = True,
    ) -> None:
        if mode not in {"shared", "task_block"}:
            raise ValueError("BSR mode must be shared or task_block")
        self.host = host
        self.mode = mode
        self.tau = tau
        self.k_min = k_min
        self.max_k = max_k
        self.applies_wrp = bool(apply_wrp)
        self.project_a_gradients = bool(project_a_gradients)
        self.retract_initialization = bool(retract_initialization)
        self.projects_a = bool(
            self.project_a_gradients or getattr(host, "projects_a", False)
        )
        self._frozen_b: dict[str, Any] = {}
        self._a_before: dict[str, Any] = {}
        self.last_wrp_violations: dict[str, tuple[float, float]] = {}
        self._validated_projectors: set[str] = set()
        self._validated_cores: set[str] = set()
        self._core_cache: dict[str, Any] = {}

    @property
    def block_manager(self) -> Any:
        return self.host.block_manager

    def _handles(self, context: Any) -> list[Any]:
        return list(iter_peft_lora_handles(context.model))

    def _projector(self, context: Any, handle: Any) -> Any:
        try:
            projector = context.method_data["projectors"][handle.name]
        except KeyError as exc:
            raise RuntimeError(
                f"missing historical projector for {handle.name}"
            ) from exc
        return projector.to(handle.a.device, torch.float32)

    def _current_a(self, handle: Any) -> Any:
        if self.mode == "shared":
            return handle.a
        span = self.block_manager.current(handle.name)
        return handle.a[span.start : span.stop]

    def on_sequence_start(self, context: Any) -> None:
        self.host.on_sequence_start(context)

    def prepare_model_for_resume(self, model: Any, state: dict[str, Any]) -> None:
        prepare = getattr(self.host, "prepare_model_for_resume", None)
        if prepare is not None:
            prepare(model, state["host"])

    def before_task(self, context: Any) -> None:
        self._validated_projectors.clear()
        self._validated_cores.clear()
        self._core_cache.clear()
        self.host.before_task(context)
        handles = self._handles(context)
        if self.mode == "task_block":
            collector = context.method_data.get("feature_collector")
            if collector is not None:
                collector.attach(handles)
        if context.task_index == 0:
            return
        with torch.no_grad():
            for handle in handles:
                if self.mode == "shared":
                    handle.b.requires_grad_(False)
                    continue
                if self.applies_wrp and self.retract_initialization:
                    current = self._current_a(handle)
                    zero = torch.zeros_like(current)
                    repaired, _, post = self._wrp(
                        context, handle, zero, current
                    )
                    current.copy_(repaired)
                    tolerance = 1e-5 * max(1.0, float(current.float().norm().item()))
                    if float(post.item()) > tolerance:
                        raise RuntimeError(
                            f"BSR initialization retraction failed for {handle.name}"
                        )

    def build_optimizer(self, parameters: Iterable[Any], config: Any) -> Any:
        return self.host.build_optimizer(parameters, config)

    def augment_loss(self, loss: Any, context: Any) -> Any:
        return self.host.augment_loss(loss, context)

    def backward(self, loss: Any, context: Any, divisor: int) -> None:
        self.host.backward(loss, context, divisor)

    def project_gradients(self, context: Any) -> None:
        self.host.project_gradients(context)
        if (
            context.task_index == 0
            or bool(getattr(self.host, "projects_a", False))
            or not self.project_a_gradients
        ):
            return
        for handle in self._handles(context):
            if handle.a.grad is None:
                raise RuntimeError(f"BSR A gradient missing for {handle.name}")
            span = self.block_manager.current(handle.name)
            gradient = handle.a.grad[span.start : span.stop]
            projector = self._projector(context, handle)
            gradient.copy_((gradient.float() @ projector).to(gradient.dtype))

    def before_optimizer_step(self, context: Any) -> None:
        self.host.before_optimizer_step(context)
        if context.task_index == 0 or not self.applies_wrp:
            return
        self._a_before = {
            handle.name: self._current_a(handle).detach().float().clone()
            for handle in self._handles(context)
        }

    def after_optimizer_step(self, context: Any) -> None:
        self.host.after_optimizer_step(context)
        if context.task_index == 0 or not self.applies_wrp:
            return
        with torch.no_grad():
            for handle in self._handles(context):
                current = self._current_a(handle)
                repaired, pre, post = self._wrp(
                    context, handle, self._a_before[handle.name], current
                )
                tolerance = 1e-5 * max(
                    1.0,
                    float(
                        (current.float() - self._a_before[handle.name])
                        .norm()
                        .item()
                    ),
                )
                if float(post.item()) > tolerance:
                    raise RuntimeError(f"BSR WRP closure failed for {handle.name}")
                current.copy_(repaired)
                self.last_wrp_violations[handle.name] = (
                    float(pre.item()),
                    float(post.item()),
                )

    def after_task(self, context: Any) -> None:
        self.host.after_task(context)
        handles = self._handles(context)
        if self.mode == "task_block":
            collector = context.method_data.get("feature_collector")
            if collector is not None:
                collector.remove_hooks()
                subspaces = collector.subspaces(
                    self.tau, self.k_min, self.max_k
                )
                context.method_data["historical_subspaces"] = subspaces
                context.method_data["historical_subspaces_task_index"] = (
                    context.task_index
                )
                context.method_data["projectors"] = {
                    name: torch.from_numpy(value.projector)
                    for name, value in subspaces.items()
                }
        if self.mode == "shared":
            for handle in handles:
                current = handle.b.detach().cpu()
                if context.task_index == 0:
                    self._frozen_b[handle.name] = current.clone()
                elif not torch.equal(current, self._frozen_b[handle.name]):
                    raise RuntimeError(f"BSR B changed after Task 1 in {handle.name}")

    def state_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "tau": self.tau,
            "k_min": self.k_min,
            "max_k": self.max_k,
            "apply_wrp": self.applies_wrp,
            "project_a_gradients": self.project_a_gradients,
            "retract_initialization": self.retract_initialization,
            "projects_a": self.projects_a,
            "frozen_b": self._frozen_b,
            "a_before": self._a_before,
            "last_wrp_violations": self.last_wrp_violations,
            "host": self.host.state_dict(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state["mode"] != self.mode:
            raise ValueError("BSR checkpoint mode differs from configured mode")
        self.tau = float(state["tau"])
        self.k_min = int(state["k_min"])
        self.max_k = int(state["max_k"])
        saved_apply_wrp = bool(state.get("apply_wrp", True))
        if saved_apply_wrp != self.applies_wrp:
            raise ValueError("BSR checkpoint WRP mode differs from configured mode")
        saved_project_a_gradients = bool(state.get("project_a_gradients", True))
        if saved_project_a_gradients != self.project_a_gradients:
            raise ValueError("BSR checkpoint gradient-projection mode differs")
        saved_retract_initialization = bool(state.get("retract_initialization", True))
        if saved_retract_initialization != self.retract_initialization:
            raise ValueError("BSR checkpoint initialization-retraction mode differs")
        saved_projects_a = bool(state.get("projects_a", self.projects_a))
        if saved_projects_a != self.projects_a:
            raise ValueError("BSR checkpoint A-projection mode differs")
        self._frozen_b = dict(state.get("frozen_b", {}))
        self._a_before = dict(state.get("a_before", {}))
        self.last_wrp_violations = dict(state.get("last_wrp_violations", {}))
        self.host.load_state_dict(state["host"])

    def _wrp(
        self, context: Any, handle: Any, before: Any, raw: Any
    ) -> tuple[Any, Any, Any]:
        subspaces = context.method_data.get("historical_subspaces", {})
        subspace = subspaces.get(handle.name)
        if subspace is not None:
            core = self._core_cache.get(handle.name)
            if core is None or core.device != raw.device:
                core = torch.as_tensor(
                    subspace.core, device=raw.device, dtype=torch.float32
                )
                self._core_cache[handle.name] = core
            validate = handle.name not in self._validated_cores
            result = wrp_tensor_from_core(
                before, raw, core, validate_core=validate
            )
            self._validated_cores.add(handle.name)
            return result
        validate = handle.name not in self._validated_projectors
        result = wrp_tensor(
            before,
            raw,
            self._projector(context, handle),
            validate_projector=validate,
        )
        self._validated_projectors.add(handle.name)
        return result
