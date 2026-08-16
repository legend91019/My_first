import math
from dataclasses import dataclass
from typing import Any

import torch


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
