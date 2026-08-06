import math
import time
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import torch

from sfor_cl.methods.base import NoOpStrategy
from sfor_cl.models.adapters import iter_peft_lora_handles
from sfor_cl.models.task_blocks import (
    BlockSpan,
    TaskBlockManager,
    initialize_task_block,
)
from sfor_cl.training.gorp_adamw import GorpAdamW


@dataclass(frozen=True, slots=True)
class GorpBasis:
    left: Any
    rank: int


@dataclass(frozen=True, slots=True)
class _MomentTarget:
    name: str
    parameter: Any
    rows: slice | None
    group: str


def _validate_projector(basis: Any, dimension: int, label: str) -> None:
    if basis.ndim != 2 or basis.shape[0] != dimension:
        raise ValueError(f"GORP {label} basis has incompatible shape")
    if not basis.isfinite().all():
        raise FloatingPointError(f"GORP {label} basis is non-finite")
    identity = torch.eye(basis.shape[1], device=basis.device, dtype=basis.dtype)
    if not torch.allclose(basis.T @ basis, identity, atol=1e-4, rtol=1e-4):
        raise ValueError(f"GORP {label} basis is not orthonormal")


def _projection_inputs(gradient: Any, *bases: Any) -> tuple[Any, tuple[Any, ...]]:
    compute_dtype = (
        torch.float32
        if gradient.dtype in {torch.bfloat16, torch.float16}
        else gradient.dtype
    )
    values = gradient.to(dtype=compute_dtype)
    projectors = tuple(
        basis.to(device=gradient.device, dtype=compute_dtype) for basis in bases
    )
    return values, projectors


def project_full(gradient: Any, left: Any, right: Any) -> Any:
    if gradient.ndim != 2:
        raise ValueError("GORP full gradient must be a matrix")
    values, (left, right) = _projection_inputs(gradient, left, right)
    _validate_projector(left, gradient.shape[0], "left")
    _validate_projector(right, gradient.shape[1], "right")
    if left.shape[1] != right.shape[1]:
        raise ValueError("GORP left and right ranks differ")
    if not gradient.isfinite().all():
        raise FloatingPointError("GORP full gradient is non-finite")
    projected = values - left @ (left.T @ values @ right) @ right.T
    return projected.to(dtype=gradient.dtype)


def project_a(gradient: Any, right: Any) -> Any:
    if gradient.ndim != 2:
        raise ValueError("GORP A gradient must be a matrix")
    values, (right,) = _projection_inputs(gradient, right)
    _validate_projector(right, gradient.shape[1], "right")
    if not gradient.isfinite().all():
        raise FloatingPointError("GORP A gradient is non-finite")
    return (values - (values @ right) @ right.T).to(dtype=gradient.dtype)


def project_b(gradient: Any, left: Any) -> Any:
    if gradient.ndim != 2:
        raise ValueError("GORP B gradient must be a matrix")
    values, (left,) = _projection_inputs(gradient, left)
    _validate_projector(left, gradient.shape[0], "left")
    if not gradient.isfinite().all():
        raise FloatingPointError("GORP B gradient is non-finite")
    return (values - left @ (left.T @ values)).to(dtype=gradient.dtype)


def project_rows(gradient: Any, left: Any) -> Any:
    if gradient.ndim != 2:
        raise ValueError("GORP projected gradient must be a matrix")
    values, (left,) = _projection_inputs(gradient, left)
    _validate_projector(left, gradient.shape[0], "left")
    if not gradient.isfinite().all():
        raise FloatingPointError("GORP projected gradient is non-finite")
    return (values - left @ (left.T @ values)).to(dtype=gradient.dtype)


def basis_from_moment(moment: Any, energy: float) -> GorpBasis:
    if moment.ndim != 2 or not 0.0 < energy <= 1.0:
        raise ValueError("GORP requires a matrix and energy in (0, 1]")
    values = moment.detach().float()
    if not values.isfinite().all():
        raise FloatingPointError("GORP moment is non-finite")
    left, singular, _vh = torch.linalg.svd(values, full_matrices=False)
    squared = singular.square()
    total = squared.sum()
    if not torch.isfinite(total) or total <= 0:
        raise RuntimeError("GORP first moment has zero energy")
    cumulative = torch.cumsum(squared, dim=0) / total
    rank = int(torch.searchsorted(cumulative, cumulative.new_tensor(energy)).item()) + 1
    left_basis, _ = torch.linalg.qr(left[:, :rank], mode="reduced")
    result = GorpBasis(left_basis, rank)
    _validate_projector(result.left, moment.shape[0], "left")
    return result


class GorpStrategy(NoOpStrategy):
    adaptation = "full_and_lora"
    execution_mode = "official_loranew_gate_proj_projection"

    def __init__(
        self, energy: float = 0.95, rank: int = 8, galore_lr: float = 1e-6
    ) -> None:
        if not 0.0 < energy <= 1.0:
            raise ValueError("GORP energy must be in (0, 1]")
        if rank <= 0:
            raise ValueError("GORP rank must be positive")
        self.energy = energy
        self.rank = rank
        self.galore_lr = galore_lr
        self.block_manager = TaskBlockManager()
        self.rep_mats: dict[str, Any] = {}
        self._moment_targets: list[_MomentTarget] = []
        self._optimizer_groups: dict[str, list[Any]] = {}

    def before_task(self, context: Any) -> None:
        handles = list(iter_peft_lora_handles(context.model))
        if not handles:
            raise RuntimeError("GORP requires Q/V PEFT layers")
        for parameter in context.model.parameters():
            parameter.requires_grad_(False)
        self.block_manager.begin_task(
            context.model,
            context.task_index,
            self.rank,
            initialize_task_block,
            {handle.name for handle in handles},
        )
        self.block_manager.snapshot_history(context.model)
        current_a: list[Any] = []
        current_b: list[Any] = []
        self._moment_targets = []
        for handle in handles:
            handle.base_weight.requires_grad_(False)
            handle.set_trainable(True, True)
            span = self.block_manager.current(handle.name)
            current_a.append(handle.a)
            current_b.append(handle.b)
            self._moment_targets.append(
                _MomentTarget(
                    f"{handle.name}.loranew_A.{handle.adapter_name}.weight",
                    handle.a,
                    slice(span.start, span.stop),
                    "qv_loranew_A",
                )
            )
        gate_proj = list(_iter_gate_proj_weights(context.model))
        if not gate_proj:
            raise RuntimeError("GORP requires full-rank mlp.gate_proj targets")
        for _, parameter in gate_proj:
            parameter.requires_grad_(True)
        self._moment_targets.extend(
            _MomentTarget(name, parameter, None, "gate_proj")
            for name, parameter in gate_proj
        )
        self._optimizer_groups = {
            "qv_loranew_A": current_a,
            "qv_loranew_B": current_b,
            "gate_proj": [parameter for _, parameter in gate_proj],
        }
        historical = sum(
            span.stop - span.start
            for spans in self.block_manager.spans.values()
            for span in spans[:-1]
        )
        current = sum(
            spans[-1].stop - spans[-1].start
            for spans in self.block_manager.spans.values()
        )
        context.method_data["gorp_trainable_parameters"] = {
            "qv_base": 0,
            "historical_lora": historical,
            "current_lora": current,
            "gate_proj": sum(parameter.numel() for _, parameter in gate_proj),
            "rep_mats_bytes": sum(
                matrix.numel() * matrix.element_size()
                for matrix in self.rep_mats.values()
            ),
            "full_rank": sum(parameter.numel() for _, parameter in gate_proj),
            "low_rank": sum(handle.a.numel() + handle.b.numel() for handle in handles),
        }

    def build_optimizer(self, parameters: Iterable[Any], config: Any) -> GorpAdamW:
        del parameters
        groups: list[dict[str, Any]] = [
            {
                "params": self._optimizer_groups.get("qv_loranew_B", ()),
                "gorp_group": "qv_loranew_B",
            },
            {
                "params": self._optimizer_groups.get("qv_loranew_A", ()),
                "gorp_group": "qv_loranew_A",
                "gp_first": True,
            },
            {
                "params": self._optimizer_groups.get("gate_proj", ()),
                "gorp_group": "gate_proj",
                "gp_first": True,
                "lr": self.galore_lr,
            },
        ]
        return GorpAdamW(
            groups,
            lr=config.learning_rate,
            betas=(config.beta1, config.beta2),
            eps=config.epsilon,
            weight_decay=config.weight_decay,
        )

    def project_gradients(self, context: Any) -> None:
        if context.task_index == 0:
            return
        with torch.no_grad():
            for target in self._moment_targets:
                basis = self.rep_mats.get(target.name)
                if basis is None:
                    continue
                gradient = target.parameter.grad
                if gradient is None:
                    raise RuntimeError(f"GORP gradient missing for {target.name}")
                if target.rows is None:
                    gradient.copy_(project_rows(gradient, basis.to(gradient.device)))
                else:
                    current = gradient[target.rows]
                    current.copy_(project_rows(current, basis.to(current.device)))

    def after_task(self, context: Any) -> None:
        self.block_manager.assert_history_unchanged(context.model)
        if not hasattr(context, "optimizer"):
            self.block_manager.remove_hooks()
            return
        if not isinstance(context.optimizer, GorpAdamW):
            raise RuntimeError("GORP requires its AdamW optimizer adapter")
        started = time.perf_counter()
        shapes: list[tuple[int, int]] = []
        selected: dict[str, int] = {}
        for target in self._moment_targets:
            moment = context.optimizer.first_moment(target.parameter)
            if target.rows is not None:
                moment = moment[target.rows]
            basis = _accumulate_basis(
                moment, self.rep_mats.get(target.name), self.energy
            )
            self.rep_mats[target.name] = basis.detach().cpu()
            shapes.append(tuple(moment.shape))
            selected[target.name] = basis.shape[1]
        elapsed = time.perf_counter() - started
        context.method_data.setdefault("gorp_svd", []).append(
            {
                "task_index": context.task_index,
                "count": len(shapes),
                "duration_seconds": elapsed,
                "peak_elements": max((math.prod(shape) for shape in shapes), default=0),
                "shapes": shapes,
                "ranks": selected,
            }
        )
        context.method_data["gorp_trainable_parameters"][
            "rep_mats_bytes"
        ] = sum(
            matrix.numel() * matrix.element_size()
            for matrix in self.rep_mats.values()
        )
        self.block_manager.remove_hooks()

    def state_dict(self) -> dict[str, Any]:
        return {
            "energy": self.energy,
            "rank": self.rank,
            "galore_lr": self.galore_lr,
            "rep_mats": self.rep_mats,
            "spans": self.block_manager.spans,
            "history": self.block_manager.history_state(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.energy = float(state["energy"])
        self.rank = int(state.get("rank", self.rank))
        self.galore_lr = float(state.get("galore_lr", self.galore_lr))
        self.rep_mats = dict(state.get("rep_mats", {}))
        self.block_manager.spans = _block_spans(state.get("spans", {}))
        self.block_manager.restore_history(state.get("history", {}))


def _accumulate_basis(moment: Any, existing: Any | None, energy: float) -> Any:
    values = moment.detach().float()
    if existing is not None and existing.numel():
        basis = existing.to(values.device, values.dtype)
        values = values - basis @ (basis.T @ values)
    try:
        update = basis_from_moment(values, energy).left
    except RuntimeError:
        return (
            existing
            if existing is not None
            else values.new_zeros((values.shape[0], 0))
        )
    combined = (
        update
        if existing is None
        else torch.cat((existing.to(update), update), dim=1)
    )
    return torch.linalg.qr(combined, mode="reduced").Q


def _iter_gate_proj_weights(model: Any) -> Iterable[tuple[str, Any]]:
    for name, module in model.named_modules():
        if name.endswith("gate_proj") and hasattr(module, "weight"):
            weight = module.weight
            if weight.ndim == 2:
                yield f"{name}.weight", weight


def _block_spans(state: Any) -> dict[str, list[BlockSpan]]:
    return {
        name: [
            value
            if isinstance(value, BlockSpan)
            else BlockSpan(
                int(value["start"]), int(value["stop"]), int(value["task_index"])
            )
            for value in values
        ]
        for name, values in dict(state).items()
    }
