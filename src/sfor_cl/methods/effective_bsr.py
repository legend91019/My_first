import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal

import torch

from sfor_cl.methods.bsr import wrp_tensor_from_core
from sfor_cl.models.adapters import iter_peft_lora_handles


@dataclass(frozen=True, slots=True)
class EffectiveUpdateAnchor:
    a: Any
    b: Any
    scaling: float


def effective_update_drift(
    a: Any,
    b: Any,
    wide_core: Any,
    anchor: EffectiveUpdateAnchor,
) -> Any:
    if a.ndim != 2 or b.ndim != 2 or wide_core.ndim != 2:
        raise ValueError("effective-update inputs must be matrices")
    if (
        b.shape[1] != a.shape[0]
        or a.shape[1] != wide_core.shape[0]
        or anchor.a.shape != a.shape
        or anchor.b.shape != b.shape
    ):
        raise ValueError("effective-update dimensions are incompatible")
    if not math.isfinite(anchor.scaling) or anchor.scaling <= 0.0:
        raise ValueError("effective-update scaling must be finite and positive")
    if not all(
        torch.isfinite(value).all()
        for value in (a, b, wide_core, anchor.a, anchor.b)
    ):
        raise FloatingPointError("effective-update inputs contain NaN or Inf")

    core = wide_core.to(device=a.device, dtype=torch.float32)
    initial_a = anchor.a.to(device=a.device, dtype=torch.float32)
    initial_b = anchor.b.to(device=b.device, dtype=torch.float32)
    current = b.float() @ (a.float() @ core)
    initial = initial_b @ (initial_a @ core)
    drift = float(anchor.scaling) * (current - initial)
    if not torch.isfinite(drift).all():
        raise FloatingPointError("effective-update drift is non-finite")
    return drift


def effective_update_bsr_loss(
    layers: dict[str, tuple[Any, Any, Any, EffectiveUpdateAnchor]],
    weight: float,
) -> tuple[Any, Any]:
    if not math.isfinite(weight) or weight < 0.0:
        raise ValueError("effective-update BSR weight must be finite and non-negative")
    if not layers:
        raise ValueError("effective-update BSR requires at least one layer")
    per_layer = [
        effective_update_drift(a, b, wide_core, anchor).square().mean()
        for a, b, wide_core, anchor in layers.values()
    ]
    raw = torch.stack(per_layer).mean()
    if not torch.isfinite(raw):
        raise FloatingPointError("effective-update BSR loss is non-finite")
    return raw * float(weight), raw


class EffectiveUpdateBsrStrategy:
    protects_b = False
    projects_a = True
    applies_wrp = True
    bounded_growth = False
    execution_mode = "bod_effective_update_repair"

    def __init__(
        self,
        host: Any,
        mode: Literal["shared", "task_block"],
        *,
        lambda_eff: float = 1.0,
        tau: float = 0.93,
        k_min: int = 4,
        max_k: int = 20,
        wide_max_k: int = 64,
        apply_wrp: bool = True,
        project_a_gradients: bool = True,
        retract_initialization: bool = True,
    ) -> None:
        if mode not in {"shared", "task_block"}:
            raise ValueError("effective-update BSR mode must be shared or task_block")
        if not math.isfinite(lambda_eff) or lambda_eff < 0.0:
            raise ValueError("effective-update BSR weight must be finite and non-negative")
        if wide_max_k <= max_k:
            raise ValueError("effective-update BSR wide rank must exceed max_k")
        self.host = host
        self.mode = mode
        self.lambda_eff = float(lambda_eff)
        self.tau = float(tau)
        self.k_min = int(k_min)
        self.max_k = int(max_k)
        self.wide_max_k = int(wide_max_k)
        self.applies_wrp = bool(apply_wrp)
        self.project_a_gradients = bool(project_a_gradients)
        self.retract_initialization = bool(retract_initialization)
        self.projects_a = bool(
            self.project_a_gradients or getattr(host, "projects_a", False)
        )
        self.anchors: dict[str, EffectiveUpdateAnchor] = {}
        self._a_before: dict[str, Any] = {}
        self.last_wrp_violations: dict[str, tuple[float, float]] = {}
        self._validated_cores: set[str] = set()
        self._core_cache: dict[str, Any] = {}
        self._wide_core_cache: dict[str, Any] = {}

    @property
    def block_manager(self) -> Any:
        return self.host.block_manager

    def _handles(self, context: Any) -> list[Any]:
        return list(iter_peft_lora_handles(context.model))

    def _subspace(self, context: Any, name: str) -> Any:
        try:
            return context.method_data["historical_subspaces"][name]
        except KeyError as exc:
            raise RuntimeError(
                f"missing historical subspace for {name}"
            ) from exc

    def _projector(self, context: Any, handle: Any) -> Any:
        projector = self._subspace(context, handle.name).projector
        return torch.as_tensor(projector, dtype=torch.float32)

    def _wide_core(self, context: Any, handle: Any) -> Any:
        cached = self._wide_core_cache.get(handle.name)
        if cached is not None and cached.device == handle.a.device:
            return cached
        core = torch.as_tensor(
            self._subspace(context, handle.name).wide_core,
            device=handle.a.device,
            dtype=torch.float32,
        )
        self._wide_core_cache[handle.name] = core
        return core

    def _current_factors(self, handle: Any) -> tuple[Any, Any]:
        if self.mode == "shared":
            return handle.a, handle.b
        span = self.block_manager.current(handle.name)
        return (
            handle.a[span.start : span.stop],
            handle.b[:, span.start : span.stop],
        )

    def on_sequence_start(self, context: Any) -> None:
        self.host.on_sequence_start(context)

    def prepare_model_for_resume(self, model: Any, state: dict[str, Any]) -> None:
        prepare = getattr(self.host, "prepare_model_for_resume", None)
        if prepare is not None:
            prepare(model, state["host"])

    def before_task(self, context: Any) -> None:
        self._validated_cores.clear()
        self._core_cache.clear()
        self._wide_core_cache.clear()
        context.method_data["historical_wide_max_k"] = self.wide_max_k
        if self.lambda_eff > 0.0:
            context.method_data["effective_bsr_loss"] = {
                "weighted_sum": 0.0,
                "raw_sum": 0.0,
                "count": 0,
            }
        else:
            context.method_data.pop("effective_bsr_loss", None)
        self.host.before_task(context)
        handles = self._handles(context)
        if self.mode == "task_block":
            collector = context.method_data.get("feature_collector")
            if collector is not None:
                collector.attach(handles)
        if context.task_index == 0:
            self.anchors = {}
            return
        context.method_data["projectors"] = {
            handle.name: self._projector(context, handle).cpu()
            for handle in handles
        }
        if self.mode == "task_block" and self.retract_initialization:
            with torch.no_grad():
                for handle in handles:
                    current_a, _ = self._current_factors(handle)
                    zero = torch.zeros_like(current_a)
                    repaired, _, post = self._wrp(context, handle, zero, current_a)
                    current_a.copy_(repaired)
                    tolerance = 1e-5 * max(
                        1.0, float(current_a.float().norm().item())
                    )
                    if float(post.item()) > tolerance:
                        raise RuntimeError(
                            f"effective-update BSR initialization failed for {handle.name}"
                        )
        self.anchors = {}
        for handle in handles:
            current_a, current_b = self._current_factors(handle)
            scaling = float(handle.layer.scaling[handle.adapter_name])
            self.anchors[handle.name] = EffectiveUpdateAnchor(
                current_a.detach().float().cpu().clone(),
                current_b.detach().float().cpu().clone(),
                scaling,
            )

    def build_optimizer(self, parameters: Iterable[Any], config: Any) -> Any:
        return self.host.build_optimizer(parameters, config)

    def augment_loss(self, loss: Any, context: Any) -> Any:
        combined = self.host.augment_loss(loss, context)
        if context.task_index == 0 or self.lambda_eff == 0.0:
            return combined
        layers = {}
        for handle in self._handles(context):
            current_a, current_b = self._current_factors(handle)
            try:
                anchor = self.anchors[handle.name]
            except KeyError as exc:
                raise RuntimeError(
                    f"missing effective-update anchor for {handle.name}"
                ) from exc
            layers[handle.name] = (
                current_a,
                current_b,
                self._wide_core(context, handle),
                anchor,
            )
        weighted, raw = effective_update_bsr_loss(layers, self.lambda_eff)
        diagnostics = context.method_data.setdefault(
            "effective_bsr_loss", {"weighted_sum": 0.0, "raw_sum": 0.0, "count": 0}
        )
        diagnostics["weighted_sum"] += float(weighted.detach().item())
        diagnostics["raw_sum"] += float(raw.detach().item())
        diagnostics["count"] += 1
        return combined + weighted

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
                raise RuntimeError(
                    f"effective-update BSR A gradient missing for {handle.name}"
                )
            gradient = handle.a.grad
            if self.mode == "task_block":
                span = self.block_manager.current(handle.name)
                gradient = gradient[span.start : span.stop]
            core = self._core(context, handle)
            safe_gradient = gradient.float() - (gradient.float() @ core) @ core.T
            projected = safe_gradient
            gradient.copy_(projected.to(gradient.dtype))

    def before_optimizer_step(self, context: Any) -> None:
        self.host.before_optimizer_step(context)
        if context.task_index == 0 or not self.applies_wrp:
            return
        self._a_before = {
            handle.name: self._current_factors(handle)[0].detach().float().clone()
            for handle in self._handles(context)
        }

    def after_optimizer_step(self, context: Any) -> None:
        self.host.after_optimizer_step(context)
        if context.task_index == 0 or not self.applies_wrp:
            return
        with torch.no_grad():
            for handle in self._handles(context):
                current_a, _ = self._current_factors(handle)
                repaired, pre, post = self._wrp(
                    context, handle, self._a_before[handle.name], current_a
                )
                tolerance = 1e-5 * max(
                    1.0,
                    float(
                        (current_a.float() - self._a_before[handle.name])
                        .norm()
                        .item()
                    ),
                )
                if float(post.item()) > tolerance:
                    raise RuntimeError(
                        f"effective-update BSR WRP closure failed for {handle.name}"
                    )
                current_a.copy_(repaired)
                self.last_wrp_violations[handle.name] = (
                    float(pre.item()),
                    float(post.item()),
                )

    def after_task(self, context: Any) -> None:
        self.host.after_task(context)
        if self.mode == "task_block":
            collector = context.method_data.get("feature_collector")
            if collector is not None:
                collector.remove_hooks()
                subspaces = collector.subspaces(
                    self.tau,
                    self.k_min,
                    self.max_k,
                    self.wide_max_k,
                )
                context.method_data["historical_subspaces"] = subspaces
                context.method_data["historical_subspaces_task_index"] = (
                    context.task_index
                )
                context.method_data["projectors"] = {
                    name: torch.from_numpy(value.projector)
                    for name, value in subspaces.items()
                }
        elif context.method_data.get("historical_subspaces_task_index") != (
            context.task_index
        ):
            raise RuntimeError("Projected LoRA host did not update BSR subspaces")

    def state_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "lambda_eff": self.lambda_eff,
            "tau": self.tau,
            "k_min": self.k_min,
            "max_k": self.max_k,
            "wide_max_k": self.wide_max_k,
            "apply_wrp": self.applies_wrp,
            "project_a_gradients": self.project_a_gradients,
            "retract_initialization": self.retract_initialization,
            "projects_a": self.projects_a,
            "anchors": self.anchors,
            "a_before": self._a_before,
            "last_wrp_violations": self.last_wrp_violations,
            "host": self.host.state_dict(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state["mode"] != self.mode:
            raise ValueError("effective-update BSR checkpoint mode differs")
        self.lambda_eff = float(state["lambda_eff"])
        self.tau = float(state["tau"])
        self.k_min = int(state["k_min"])
        self.max_k = int(state["max_k"])
        self.wide_max_k = int(state["wide_max_k"])
        if bool(state.get("apply_wrp", True)) != self.applies_wrp:
            raise ValueError("effective-update BSR checkpoint WRP mode differs")
        if bool(state.get("project_a_gradients", True)) != self.project_a_gradients:
            raise ValueError(
                "effective-update BSR checkpoint gradient-projection mode differs"
            )
        if bool(state.get("retract_initialization", True)) != self.retract_initialization:
            raise ValueError(
                "effective-update BSR checkpoint initialization-retraction mode differs"
            )
        if bool(state.get("projects_a", self.projects_a)) != self.projects_a:
            raise ValueError("effective-update BSR checkpoint A-projection mode differs")
        self.anchors = dict(state.get("anchors", {}))
        self._a_before = dict(state.get("a_before", {}))
        self.last_wrp_violations = dict(state.get("last_wrp_violations", {}))
        self.host.load_state_dict(state["host"])

    def _core(self, context: Any, handle: Any) -> Any:
        cached = self._core_cache.get(handle.name)
        if cached is not None and cached.device == handle.a.device:
            return cached
        core = torch.as_tensor(
            self._subspace(context, handle.name).core,
            device=handle.a.device,
            dtype=torch.float32,
        )
        self._core_cache[handle.name] = core
        return core

    def _wrp(
        self, context: Any, handle: Any, before: Any, raw: Any
    ) -> tuple[Any, Any, Any]:
        core = self._core(context, handle)
        validate = handle.name not in self._validated_cores
        result = wrp_tensor_from_core(
            before, raw, core, validate_core=validate
        )
        self._validated_cores.add(handle.name)
        return result
