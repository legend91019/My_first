import pytest
import torch

from sfor_cl.methods.effective_bsr import (
    EffectiveUpdateAnchor,
    effective_update_bsr_loss,
    effective_update_drift,
)


def _factors() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    a = torch.tensor(
        [[1.0, 2.0, 0.0], [0.5, -1.0, 1.0]], requires_grad=True
    )
    b = torch.tensor(
        [[1.0, 0.5], [0.0, 2.0], [-1.0, 1.0]], requires_grad=True
    )
    core = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    return a, b, core


def test_effective_update_loss_is_zero_at_anchor() -> None:
    a, b, core = _factors()
    anchor = EffectiveUpdateAnchor(
        a.detach().clone(), b.detach().clone(), scaling=4.0
    )

    weighted, raw = effective_update_bsr_loss(
        {"q_proj": (a, b, core, anchor)}, weight=0.1
    )

    assert weighted.item() == pytest.approx(0.0)
    assert raw.item() == pytest.approx(0.0)


def test_effective_update_loss_is_positive_and_reaches_both_factors() -> None:
    a, b, core = _factors()
    anchor = EffectiveUpdateAnchor(
        (a.detach() - 0.25).clone(),
        (b.detach() + 0.5).clone(),
        scaling=2.0,
    )

    weighted, raw = effective_update_bsr_loss(
        {"q_proj": (a, b, core, anchor)}, weight=0.5
    )
    weighted.backward()

    assert weighted.item() == pytest.approx(raw.item() * 0.5)
    assert raw.item() > 0.0
    assert a.grad is not None
    assert b.grad is not None
    assert torch.isfinite(a.grad).all() and a.grad.abs().sum().item() > 0.0
    assert torch.isfinite(b.grad).all() and b.grad.abs().sum().item() > 0.0


def test_effective_update_drift_is_gauge_invariant() -> None:
    a, b, core = _factors()
    anchor = EffectiveUpdateAnchor(
        (a.detach() - 0.25).clone(),
        (b.detach() + 0.5).clone(),
        scaling=2.0,
    )

    original = effective_update_drift(a, b, core, anchor)
    rescaled_anchor = EffectiveUpdateAnchor(
        anchor.a / 3.0,
        anchor.b * 3.0,
        anchor.scaling,
    )
    rescaled = effective_update_drift(
        a / 3.0,
        b * 3.0,
        core,
        rescaled_anchor,
    )

    torch.testing.assert_close(rescaled, original)


def test_effective_update_drift_does_not_materialize_full_ba() -> None:
    a = torch.randn(2, 101)
    b = torch.randn(103, 2)
    core = torch.randn(101, 3)
    anchor = EffectiveUpdateAnchor(a.clone(), b.clone(), scaling=1.0)

    with torch.autograd.profiler.profile(record_shapes=True) as profile:
        effective_update_drift(a + 0.1, b - 0.1, core, anchor)

    matrix_multiplications = [
        event.input_shapes
        for event in profile.function_events
        if event.name in {"aten::mm", "aten::matmul"}
    ]
    assert not any(
        shapes[:2] == [[103, 2], [2, 101]] for shapes in matrix_multiplications
    )


@pytest.mark.parametrize("weight", [-1.0, float("nan"), float("inf")])
def test_effective_update_loss_rejects_invalid_weight(weight: float) -> None:
    a, b, core = _factors()
    anchor = EffectiveUpdateAnchor(a.detach(), b.detach(), scaling=1.0)

    with pytest.raises(ValueError, match="weight"):
        effective_update_bsr_loss(
            {"q_proj": (a, b, core, anchor)}, weight=weight
        )


def test_effective_update_drift_rejects_incompatible_core() -> None:
    a, b, _ = _factors()
    anchor = EffectiveUpdateAnchor(a.detach(), b.detach(), scaling=1.0)

    with pytest.raises(ValueError, match="dimensions"):
        effective_update_drift(a, b, torch.eye(4), anchor)
