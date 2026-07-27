import math
import time
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import torch

from sfor_cl.methods.base import NoOpStrategy
from sfor_cl.models.adapters import iter_peft_lora_handles
from sfor_cl.training.gorp_adamw import GorpAdamW


@dataclass(frozen=True, slots=True)
class GorpBasis:
    left: Any
    right: Any
    rank: int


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


def basis_from_moment(moment: Any, energy: float) -> GorpBasis:
    if moment.ndim != 2 or not 0.0 < energy <= 1.0:
        raise ValueError("GORP requires a matrix and energy in (0, 1]")
    values = moment.detach().float()
    if not values.isfinite().all():
        raise FloatingPointError("GORP moment is non-finite")
    left, singular, vh = torch.linalg.svd(values, full_matrices=False)
    squared = singular.square()
    total = squared.sum()
    if not torch.isfinite(total) or total <= 0:
        raise RuntimeError("GORP first moment has zero energy")
    cumulative = torch.cumsum(squared, dim=0) / total
    rank = int(torch.searchsorted(cumulative, cumulative.new_tensor(energy)).item()) + 1
    left_basis, _ = torch.linalg.qr(left[:, :rank], mode="reduced")
    right_basis, _ = torch.linalg.qr(vh[:rank].T, mode="reduced")
    result = GorpBasis(left_basis, right_basis, rank)
    _validate_projector(result.left, moment.shape[0], "left")
    _validate_projector(result.right, moment.shape[1], "right")
    return result


class GorpStrategy(NoOpStrategy):
    adaptation = "full_and_lora"
    execution_mode = "adam_first_moment_projection"

    def __init__(self, energy: float = 0.95) -> None:
        if not 0.0 < energy <= 1.0:
            raise ValueError("GORP energy must be in (0, 1]")
        self.energy = energy
        self.bases: dict[str, list[GorpBasis]] = {}

    def before_task(self, context: Any) -> None:
        handles = list(iter_peft_lora_handles(context.model))
        if not handles:
            raise RuntimeError("GORP requires Q/V PEFT layers")
        for handle in handles:
            handle.base_weight.requires_grad_(True)
            handle.set_trainable(True, True)
        context.method_data["gorp_trainable_parameters"] = {
            "full_rank": sum(handle.base_weight.numel() for handle in handles),
            "low_rank": sum(
                handle.a.numel() + handle.b.numel() for handle in handles
            ),
        }

    def build_optimizer(self, parameters: Iterable[Any], config: Any) -> GorpAdamW:
        return GorpAdamW(
            parameters,
            lr=config.learning_rate,
            betas=(config.beta1, config.beta2),
            eps=config.epsilon,
            weight_decay=config.weight_decay,
        )

    def project_gradients(self, context: Any) -> None:
        if context.task_index == 0:
            return
        for handle in iter_peft_lora_handles(context.model):
            history = self.bases.get(handle.name)
            if not history:
                raise RuntimeError(f"GORP basis missing for {handle.name}")
            gradients = (
                handle.base_weight.grad,
                handle.a.grad,
                handle.b.grad,
            )
            if any(gradient is None for gradient in gradients):
                raise RuntimeError(f"GORP gradient missing for {handle.name}")
            full, a, b = gradients
            with torch.no_grad():
                for basis in history:
                    left = basis.left.to(full.device)
                    right = basis.right.to(full.device)
                    full.copy_(project_full(full, left, right))
                    a.copy_(project_a(a, right.to(a.device)))
                    b.copy_(project_b(b, left.to(b.device)))

    def after_task(self, context: Any) -> None:
        if not isinstance(context.optimizer, GorpAdamW):
            raise RuntimeError("GORP requires its AdamW optimizer adapter")
        started = time.perf_counter()
        shapes: list[tuple[int, int]] = []
        selected: dict[str, int] = {}
        for handle in iter_peft_lora_handles(context.model):
            moment = context.optimizer.first_moment(handle.base_weight)
            basis = basis_from_moment(moment, self.energy)
            self.bases.setdefault(handle.name, []).append(
                GorpBasis(
                    basis.left.detach().cpu(),
                    basis.right.detach().cpu(),
                    basis.rank,
                )
            )
            shapes.append(tuple(moment.shape))
            selected[handle.name] = basis.rank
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

    def state_dict(self) -> dict[str, Any]:
        return {"energy": self.energy, "bases": self.bases}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.energy = float(state["energy"])
        self.bases = {
            name: list(layer_bases)
            for name, layer_bases in state.get("bases", {}).items()
        }
