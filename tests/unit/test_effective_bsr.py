from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from sfor_cl.config.schema import MethodConfig
from sfor_cl.methods.base_svd import BaseSvdStrategy
from sfor_cl.methods.effective_bsr import (
    EffectiveUpdateAnchor,
    EffectiveUpdateBsrStrategy,
    effective_update_bsr_loss,
    effective_update_drift,
)
from sfor_cl.methods.registry import create_method
from sfor_cl.models.adapters import iter_peft_lora_handles
from sfor_cl.subspaces.features import HistoricalSubspace
from tests.unit.test_sd_lora import TinyPeftLayer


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


class _TinyProjectionModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = TinyPeftLayer(rank=1)
        self.v_proj = TinyPeftLayer(rank=1)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.q_proj(values) + self.v_proj(values)


def _subspaces(model: nn.Module) -> dict[str, HistoricalSubspace]:
    result = {}
    for handle in iter_peft_lora_handles(model):
        result[handle.name] = HistoricalSubspace(
            core=np.array([[1.0], [0.0]], dtype=np.float32),
            wide_core=np.eye(2, dtype=np.float32),
            projector=np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.float32),
            singular_values=np.array([2.0, 1.0], dtype=np.float32),
            k_layer=1,
            wide_rank=2,
        )
    return result


def _context(model: nn.Module, task_index: int) -> SimpleNamespace:
    subspaces = _subspaces(model)
    return SimpleNamespace(
        task_index=task_index,
        task_name=f"task_{task_index}",
        model=model,
        method_data={
            "historical_subspaces": subspaces,
            "projectors": {
                name: torch.from_numpy(value.projector)
                for name, value in subspaces.items()
            },
        },
    )


def test_bod_projected_keeps_b_trainable_and_retracts_with_shared_wrp() -> None:
    model = _TinyProjectionModel()
    strategy = create_method(
        "bod_projected_lora",
        MethodConfig(name="bod_projected_lora", rank=1),
    )
    context = _context(model, task_index=1)

    strategy.before_task(context)
    assert all(handle.b.requires_grad for handle in strategy._handles(context))
    strategy.before_optimizer_step(context)
    with torch.no_grad():
        for handle in strategy._handles(context):
            handle.a.add_(torch.tensor([[3.0, 4.0]]))
    strategy.after_optimizer_step(context)

    for handle in strategy._handles(context):
        assert handle.a[0, 0].item() == pytest.approx(
            strategy._a_before[handle.name][0, 0].item()
        )
        assert strategy.last_wrp_violations[handle.name][1] == pytest.approx(0.0)


def test_bod_olora_anchors_only_current_block_and_preserves_history() -> None:
    model = _TinyProjectionModel()
    strategy = create_method(
        "bod_olora", MethodConfig(name="bod_olora", rank=1)
    )
    first = SimpleNamespace(
        task_index=0, task_name="task_0", model=model, method_data={}
    )
    strategy.before_task(first)
    with torch.no_grad():
        for handle in strategy._handles(first):
            handle.a.fill_(1.0)
            handle.b.fill_(2.0)
    strategy.after_task(first)
    history = {
        handle.name: (handle.a.detach().clone(), handle.b.detach().clone())
        for handle in strategy._handles(first)
    }
    second = _context(model, task_index=1)

    strategy.before_task(second)

    for handle in strategy._handles(second):
        span = strategy.block_manager.current(handle.name)
        anchor = strategy.anchors[handle.name]
        assert anchor.a.shape == handle.a[span.start : span.stop].shape
        assert anchor.b.shape == handle.b[:, span.start : span.stop].shape
        torch.testing.assert_close(handle.a[: span.start], history[handle.name][0])
        torch.testing.assert_close(handle.b[:, : span.start], history[handle.name][1])


class _CountingProjectedHost(BaseSvdStrategy):
    def __init__(self) -> None:
        super().__init__()
        self.projection_calls = 0

    def project_gradients(self, context: SimpleNamespace) -> None:
        self.projection_calls += 1
        super().project_gradients(context)


def test_bod_projected_delegates_host_projection_exactly_once() -> None:
    model = _TinyProjectionModel()
    host = _CountingProjectedHost()
    strategy = EffectiveUpdateBsrStrategy(host, "shared")
    context = _context(model, task_index=1)
    strategy.before_task(context)
    model(torch.ones(1, 2)).sum().backward()

    strategy.project_gradients(context)

    assert host.projection_calls == 1


def test_effective_bsr_state_round_trip_restores_anchors_and_host() -> None:
    model = _TinyProjectionModel()
    strategy = create_method(
        "bod_projected_lora",
        MethodConfig(name="bod_projected_lora", rank=1),
    )
    strategy.before_task(_context(model, task_index=1))
    state = strategy.state_dict()
    restored = create_method(
        "bod_projected_lora",
        MethodConfig(name="bod_projected_lora", rank=1),
    )

    restored.load_state_dict(state)

    assert restored.mode == strategy.mode
    assert restored.lambda_eff == strategy.lambda_eff
    assert restored.host.state_dict() == strategy.host.state_dict()
    assert restored.anchors.keys() == strategy.anchors.keys()
    for name in restored.anchors:
        torch.testing.assert_close(restored.anchors[name].a, strategy.anchors[name].a)
        torch.testing.assert_close(restored.anchors[name].b, strategy.anchors[name].b)


def test_effective_bsr_resets_loss_diagnostics_at_each_task_start() -> None:
    model = _TinyProjectionModel()
    strategy = create_method(
        "bod_projected_lora",
        MethodConfig(name="bod_projected_lora", rank=1),
    )
    context = _context(model, task_index=1)
    context.method_data["effective_bsr_loss"] = {
        "weighted_sum": 99.0,
        "raw_sum": 99.0,
        "count": 7,
    }

    strategy.before_task(context)

    assert context.method_data["effective_bsr_loss"] == {
        "weighted_sum": 0.0,
        "raw_sum": 0.0,
        "count": 0,
    }


@pytest.mark.parametrize(
    ("name", "apply_wrp", "project_a", "retract"),
    [
        ("olora_effective_only", False, False, False),
        ("olora_bsr_clean", True, False, False),
    ],
)
def test_clean_olora_effective_variants_have_independent_components(
    name: str, apply_wrp: bool, project_a: bool, retract: bool
) -> None:
    strategy = create_method(name, MethodConfig(name=name, rank=1))

    assert strategy.host.weight == pytest.approx(0.5)
    assert strategy.lambda_eff == pytest.approx(1.0)
    assert strategy.applies_wrp is apply_wrp
    assert strategy.project_a_gradients is project_a
    assert strategy.retract_initialization is retract
    assert strategy.projects_a is False


def test_olora_hard_only_bundles_legacy_hard_protection_without_effective_loss() -> None:
    strategy = create_method(
        "olora_hard_only", MethodConfig(name="olora_hard_only", rank=1)
    )

    assert strategy.host.weight == pytest.approx(0.5)
    assert strategy.lambda_eff == pytest.approx(0.0)
    assert strategy.applies_wrp is True
    assert strategy.project_a_gradients is True
    assert strategy.retract_initialization is True
    assert strategy.projects_a is True


@pytest.mark.parametrize(
    "name",
    (
        "olora_hard_only",
        "olora_retraction_only",
        "olora_retraction_projection",
    ),
)
def test_olora_hard_variants_skip_effective_update_loss_and_diagnostics(
    name: str,
) -> None:
    model = _TinyProjectionModel()
    strategy = create_method(name, MethodConfig(name=name, rank=1))
    first = _context(model, task_index=0)
    strategy.before_task(first)
    assert "effective_bsr_loss" not in first.method_data
    context = _context(model, task_index=1)
    context.method_data["effective_bsr_loss"] = {
        "weighted_sum": 0.0,
        "raw_sum": 0.0,
        "count": 0,
    }

    loss = torch.tensor(3.0, requires_grad=True)
    result = strategy.augment_loss(loss, context)

    expected = strategy.host.augment_loss(loss, context)
    torch.testing.assert_close(result, expected)
    assert context.method_data["effective_bsr_loss"]["count"] == 0


@pytest.mark.parametrize(
    ("name", "project_a"),
    [
        ("olora_retraction_only", False),
        ("olora_retraction_projection", True),
    ],
)
def test_olora_hard_nested_variants_only_enable_declared_components(
    name: str, project_a: bool
) -> None:
    strategy = create_method(name, MethodConfig(name=name, rank=1))

    assert strategy.lambda_eff == pytest.approx(0.0)
    assert strategy.retract_initialization is True
    assert strategy.project_a_gradients is project_a
    assert strategy.applies_wrp is False


def test_retraction_only_is_function_preserving_and_does_not_touch_history() -> None:
    model = _TinyProjectionModel()
    strategy = create_method(
        "olora_retraction_only",
        MethodConfig(name="olora_retraction_only", rank=1),
    )
    first = _context(model, task_index=0)
    strategy.before_task(first)
    with torch.no_grad():
        for handle in strategy._handles(first):
            handle.a.copy_(torch.tensor([[1.0, 2.0]]))
            handle.b.copy_(torch.tensor([[3.0], [4.0]]))
    strategy.after_task(first)
    history = {
        handle.name: (handle.a.detach().clone(), handle.b.detach().clone())
        for handle in strategy._handles(first)
    }
    values = torch.tensor([[0.25, -0.5]])
    output_before = model(values).detach().clone()

    second = _context(model, task_index=1)
    strategy.before_task(second)

    torch.testing.assert_close(model(values), output_before)
    for handle in strategy._handles(second):
        span = strategy.block_manager.current(handle.name)
        core = torch.as_tensor(second.method_data["historical_subspaces"][handle.name].core)
        torch.testing.assert_close(
            handle.a[span.start : span.stop].float() @ core,
            torch.zeros((span.stop - span.start, core.shape[1])),
            atol=1e-6,
            rtol=1e-6,
        )
        assert torch.count_nonzero(handle.b[:, span.start : span.stop]) == 0
        torch.testing.assert_close(handle.a[: span.start], history[handle.name][0])
        torch.testing.assert_close(handle.b[:, : span.start], history[handle.name][1])
