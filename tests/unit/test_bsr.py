from types import SimpleNamespace

import pytest
import torch
from torch import nn

from sfor_cl.config.schema import MethodConfig
from sfor_cl.methods.bsr import wrp_tensor
from sfor_cl.methods.registry import create_method
from tests.unit.test_sd_lora import TinyPeftLayer


def test_wrp_retracts_only_the_blocked_residual() -> None:
    before = torch.tensor([[1.0, 1.0]])
    raw = torch.tensor([[3.0, 4.0]])
    safe = torch.tensor([[1.0, 0.0], [0.0, 0.0]])

    repaired, pre, post = wrp_tensor(before, raw, safe)

    assert torch.equal(repaired, torch.tensor([[3.0, 1.0]]))
    assert pre.item() > 0.0
    assert post.item() == pytest.approx(0.0)


def test_wrp_residual_check_does_not_materialize_identity(monkeypatch) -> None:
    before = torch.tensor([[1.0, 1.0]])
    raw = torch.tensor([[3.0, 4.0]])
    safe = torch.tensor([[1.0, 0.0], [0.0, 0.0]])

    def fail_identity(*args, **kwargs):
        raise AssertionError("WRP residual path must not allocate an identity matrix")

    monkeypatch.setattr(torch, "eye", fail_identity)
    repaired, _, post = wrp_tensor(before, raw, safe)

    assert torch.equal(repaired, torch.tensor([[3.0, 1.0]]))
    assert post.item() == pytest.approx(0.0)


class _TwoProjectionModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = TinyPeftLayer(rank=1)
        self.v_proj = TinyPeftLayer(rank=1)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.q_proj(values) + self.v_proj(values)


@pytest.mark.parametrize("name", ["olora_bsr", "sd_lora_bsr"])
def test_task_block_bsr_keeps_new_b_trainable(name: str) -> None:
    model = _TwoProjectionModel()
    strategy = create_method(name, MethodConfig(name=name, rank=1))
    context = SimpleNamespace(task_index=0, model=model, method_data={})
    strategy.before_task(context)
    strategy.after_task(context)
    context.task_index = 1
    context.method_data["projectors"] = {
        handle.name: torch.eye(2) for handle in strategy._handles(context)
    }

    strategy.before_task(context)

    for handle in strategy._handles(context):
        span = strategy.block_manager.current(handle.name)
        assert handle.b[:, span.start : span.stop].requires_grad


def test_olora_wrp_only_preserves_orthogonality_and_only_adds_wrp() -> None:
    strategy = create_method(
        "olora_wrp_only", MethodConfig(name="olora_wrp_only", rank=1)
    )

    assert strategy.host.weight == pytest.approx(0.5)
    assert strategy.applies_wrp
    assert strategy.host.projects_a is False
    assert strategy.projects_a is False
    assert strategy.project_a_gradients is False
    assert strategy.retract_initialization is False


def test_olora_bsr_no_wrp_keeps_orthogonality_but_disables_wrp() -> None:
    strategy = create_method(
        "olora_bsr_no_wrp", MethodConfig(name="olora_bsr_no_wrp", rank=1)
    )

    assert strategy.host.weight == pytest.approx(0.5)
    assert not strategy.applies_wrp
    assert strategy.host.projects_a is False
    restored = create_method(
        "olora_bsr_no_wrp", MethodConfig(name="olora_bsr_no_wrp", rank=1)
    )
    restored.load_state_dict(strategy.state_dict())
    assert not restored.applies_wrp


def test_shared_bsr_freezes_b_after_task_one_and_reuses_host_projection() -> None:
    model = _TwoProjectionModel()
    strategy = create_method("sfor", MethodConfig(name="sfor", rank=1))
    context = SimpleNamespace(task_index=0, model=model, method_data={})
    strategy.before_task(context)
    strategy.after_task(context)
    context.task_index = 1
    context.method_data["projectors"] = {
        handle.name: torch.eye(2) for handle in strategy._handles(context)
    }

    strategy.before_task(context)

    assert strategy.host.projects_a
    assert all(not handle.b.requires_grad for handle in strategy._handles(context))


def test_sfor_registry_always_returns_the_canonical_bsr_composition() -> None:
    strategy = create_method("sfor")

    assert strategy.mode == "shared"
    assert strategy.host.projects_a


def test_task_block_bsr_projects_and_retracts_only_current_a() -> None:
    model = _TwoProjectionModel()
    strategy = create_method("olora_bsr", MethodConfig(name="olora_bsr", rank=1))
    context = SimpleNamespace(task_index=0, model=model, method_data={})
    strategy.before_task(context)
    with torch.no_grad():
        for handle in strategy._handles(context):
            handle.a.fill_(1.0)
            handle.b.fill_(1.0)
    strategy.after_task(context)
    historical = {
        handle.name: handle.a.detach().clone() for handle in strategy._handles(context)
    }
    context.task_index = 1
    context.method_data["projectors"] = {
        handle.name: torch.tensor([[1.0, 0.0], [0.0, 0.0]])
        for handle in strategy._handles(context)
    }
    strategy.before_task(context)
    loss = model(torch.tensor([[1.0, 1.0]])).sum()
    loss.backward()
    strategy.project_gradients(context)
    strategy.before_optimizer_step(context)
    with torch.no_grad():
        for handle in strategy._handles(context):
            span = strategy.block_manager.current(handle.name)
            handle.a[span.start : span.stop].add_(torch.tensor([[2.0, 3.0]]))
    strategy.after_optimizer_step(context)

    for handle in strategy._handles(context):
        span = strategy.block_manager.current(handle.name)
        assert torch.equal(handle.a[: span.start], historical[handle.name])
        assert handle.a[span.start :, 1].item() == pytest.approx(0.0)
        assert strategy.last_wrp_violations[handle.name][1] == pytest.approx(0.0)


def test_olora_bsr_host_state_round_trips() -> None:
    model = _TwoProjectionModel()
    strategy = create_method("olora_bsr", MethodConfig(name="olora_bsr", rank=1))
    context = SimpleNamespace(task_index=0, model=model, method_data={})
    strategy.before_task(context)
    strategy.after_task(context)

    restored = create_method("olora_bsr", MethodConfig(name="olora_bsr", rank=1))
    restored.load_state_dict(strategy.state_dict())

    assert restored.block_manager.spans == strategy.block_manager.spans
