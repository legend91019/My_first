import math
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class LayerFactorAnchor:
    a: Any
    b: Any
    scaling: float
    rank: int


@dataclass(frozen=True, slots=True)
class LayerTrace:
    layer: str
    historical_rank: int
    current_rank: int
    anchor_a_norm: float
    anchor_b_norm: float
    a_drift_norm: float
    b_drift_norm: float
    relative_a_drift: float
    relative_b_drift: float
    effective_drift_norm: float
    historical_effective_drift_norm: float
    new_block_effective_norm: float
    old_subspace_drift_norm: float
    old_subspace_ratio: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _finite_matrix(value: Any, name: str) -> Any:
    import torch

    tensor = torch.as_tensor(value).detach().float()
    if tensor.ndim != 2:
        raise ValueError(f"{name} must be a matrix")
    if not torch.isfinite(tensor).all():
        raise FloatingPointError(f"{name} must be finite")
    return tensor


def _scaled_map_norm_squared(left: Any, right: Any) -> Any:
    gram_left = left.T @ left
    gram_right = right @ right.T
    return (gram_left * gram_right.T).sum().clamp_min(0.0)


def capture_factor_anchor(a: Any, b: Any, scaling: float) -> LayerFactorAnchor:
    factor_a = _finite_matrix(a, "anchor A")
    factor_b = _finite_matrix(b, "anchor B")
    if factor_b.shape[1] != factor_a.shape[0]:
        raise ValueError("anchor B/A inner dimensions must match")
    if not math.isfinite(scaling) or scaling <= 0.0:
        raise ValueError("anchor scaling must be finite and positive")
    return LayerFactorAnchor(
        factor_a.cpu().clone(),
        factor_b.cpu().clone(),
        float(scaling),
        int(factor_a.shape[0]),
    )


def measure_layer_trace(
    layer: str,
    current_a: Any,
    current_b: Any,
    scaling: float,
    anchor: LayerFactorAnchor,
    old_basis: Any,
) -> LayerTrace:
    import torch

    factor_a = _finite_matrix(current_a, "current A")
    factor_b = _finite_matrix(current_b, "current B")
    basis = _finite_matrix(old_basis, "old basis")
    if factor_b.shape[1] != factor_a.shape[0]:
        raise ValueError("current B/A inner dimensions must match")
    if factor_a.shape[0] < anchor.rank:
        raise ValueError("LoRA rank cannot shrink after the Task-1 anchor")
    if factor_a.shape[1] != anchor.a.shape[1] or factor_b.shape[0] != anchor.b.shape[0]:
        raise ValueError("current and anchor LoRA maps must share input/output sizes")
    if basis.shape[0] != factor_a.shape[1]:
        raise ValueError("old basis must span the LoRA input dimension")
    if not math.isfinite(scaling) or scaling <= 0.0:
        raise ValueError("current scaling must be finite and positive")

    device = factor_a.device
    anchor_a = anchor.a.to(device=device, dtype=torch.float32)
    anchor_b = anchor.b.to(device=device, dtype=torch.float32)
    basis = basis.to(device=device, dtype=torch.float32)
    historical_a = factor_a[: anchor.rank]
    historical_b = factor_b[:, : anchor.rank]
    a_delta = historical_a - anchor_a
    b_delta = historical_b - anchor_b
    anchor_a_norm = float(torch.linalg.vector_norm(anchor_a).item())
    anchor_b_norm = float(torch.linalg.vector_norm(anchor_b).item())
    a_drift = float(torch.linalg.vector_norm(a_delta).item())
    b_drift = float(torch.linalg.vector_norm(b_delta).item())

    left = torch.cat(
        (factor_b * float(scaling), -anchor_b * float(anchor.scaling)), dim=1
    )
    right = torch.cat((factor_a, anchor_a), dim=0)
    total_squared = _scaled_map_norm_squared(left, right)
    old_squared = _scaled_map_norm_squared(left, right @ basis)

    historical_left = torch.cat(
        (
            historical_b * float(scaling),
            -anchor_b * float(anchor.scaling),
        ),
        dim=1,
    )
    historical_right = torch.cat((historical_a, anchor_a), dim=0)
    historical_squared = _scaled_map_norm_squared(
        historical_left, historical_right
    )
    if factor_a.shape[0] > anchor.rank:
        new_squared = _scaled_map_norm_squared(
            factor_b[:, anchor.rank :] * float(scaling),
            factor_a[anchor.rank :],
        )
    else:
        new_squared = total_squared.new_zeros(())

    total = math.sqrt(float(total_squared.item()))
    old = math.sqrt(float(old_squared.item()))
    return LayerTrace(
        layer=layer,
        historical_rank=anchor.rank,
        current_rank=int(factor_a.shape[0]),
        anchor_a_norm=anchor_a_norm,
        anchor_b_norm=anchor_b_norm,
        a_drift_norm=a_drift,
        b_drift_norm=b_drift,
        relative_a_drift=a_drift / max(anchor_a_norm, 1e-12),
        relative_b_drift=b_drift / max(anchor_b_norm, 1e-12),
        effective_drift_norm=total,
        historical_effective_drift_norm=math.sqrt(
            float(historical_squared.item())
        ),
        new_block_effective_norm=math.sqrt(float(new_squared.item())),
        old_subspace_drift_norm=old,
        old_subspace_ratio=old / max(total, 1e-12) if total > 0.0 else 0.0,
    )


def aggregate_layer_traces(traces: Iterable[LayerTrace]) -> dict[str, float]:
    rows = tuple(traces)
    if not rows:
        raise ValueError("at least one layer trace is required")

    def energy(name: str) -> float:
        return math.sqrt(sum(float(getattr(row, name)) ** 2 for row in rows))

    a_drift = energy("a_drift_norm")
    b_drift = energy("b_drift_norm")
    anchor_a = energy("anchor_a_norm")
    anchor_b = energy("anchor_b_norm")
    effective = energy("effective_drift_norm")
    old = energy("old_subspace_drift_norm")
    return {
        "a_drift_norm": a_drift,
        "b_drift_norm": b_drift,
        "relative_a_drift": a_drift / max(anchor_a, 1e-12),
        "relative_b_drift": b_drift / max(anchor_b, 1e-12),
        "effective_drift_norm": effective,
        "historical_effective_drift_norm": energy(
            "historical_effective_drift_norm"
        ),
        "new_block_effective_norm": energy("new_block_effective_norm"),
        "old_subspace_drift_norm": old,
        "old_subspace_ratio": old / max(effective, 1e-12)
        if effective > 0.0
        else 0.0,
    }
