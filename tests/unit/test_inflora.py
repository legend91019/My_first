from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sfor_cl.methods.inflora import (
    InfLoraStrategy,
    inflora_a_initialization,
    inflora_threshold,
)
from sfor_cl.models.adapters import PeftLoraHandle
from tests.integration.test_adapted_methods_tiny import _TinyModel


def test_inflora_initializes_a_from_routed_feature_svd_and_freezes_it() -> None:
    features = torch.tensor(
        [[3.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 1.0]]
    )

    a = inflora_a_initialization(features, rank=2, projector=torch.eye(3))

    assert torch.allclose(a @ a.T, torch.eye(2), atol=1e-5)
    assert torch.allclose(a.abs(), torch.eye(3)[:2].abs(), atol=1e-5)


def test_inflora_threshold_uses_official_task_interpolation() -> None:
    assert inflora_threshold(0.95, 0.99, 2, 4) == pytest.approx(0.97)


def test_inflora_two_tasks_freeze_a_and_history_and_round_trip_state() -> None:
    model = _TinyModel()
    phases: list[str] = []

    def collect(task_name: str, phase: str) -> dict[str, np.ndarray]:
        assert task_name == "task"
        phases.append(phase)
        return {"block.q_proj": np.diag([10.0, 1.0]).astype(np.float32)}

    strategy = InfLoraStrategy(
        rank=1,
        lambda_start=0.95,
        lambda_end=0.99,
    )
    context = SimpleNamespace(
        task_index=0,
        task_name="task",
        model=model,
        method_data={"task_feature_collector": collect, "total_tasks": 2},
    )
    strategy.before_task(context)
    first = PeftLoraHandle("block.q_proj", model.block.q_proj)
    assert not first.a.requires_grad
    assert first.b.requires_grad
    torch.testing.assert_close(
        first.a.abs(), torch.tensor([[1.0, 0.0]]) / np.sqrt(3.0)
    )
    with torch.no_grad():
        first.b.fill_(1.0)
    first_output = model(torch.tensor([[1.0, 2.0]])).detach().clone()
    strategy.after_task(context)
    historical_a = first.a.detach().clone()
    historical_b = first.b.detach().clone()

    context.task_index = 1
    strategy.before_task(context)
    second = PeftLoraHandle("block.q_proj", model.block.q_proj)
    assert not second.a.requires_grad
    assert second.b.requires_grad
    with torch.no_grad():
        second.b[:, 1:].fill_(1.0)
    output = model(torch.tensor([[1.0, 2.0]]))
    assert not torch.equal(output.detach(), first_output)
    output.sum().backward()
    assert second.a.grad is None
    assert torch.equal(second.b.grad[:, :1], torch.zeros_like(second.b.grad[:, :1]))
    assert torch.count_nonzero(second.b.grad[:, 1:]).item() > 0
    torch.optim.SGD((second.b,), lr=0.1).step()
    assert torch.equal(second.a[:1], historical_a)
    assert torch.equal(second.b[:, :1], historical_b)
    strategy.after_task(context)

    state = strategy.state_dict()
    restored = InfLoraStrategy(rank=1)
    restored.load_state_dict(state)
    assert restored.state_dict()["dual_gpm"].keys() == state["dual_gpm"].keys()
    for name, item in state["dual_gpm"].items():
        np.testing.assert_array_equal(
            restored.state_dict()["dual_gpm"][name]["basis"], item["basis"]
        )
    assert phases == ["pre", "post", "pre", "post"]
    assert strategy.diagnostics[-1]["threshold"] == pytest.approx(0.97)
    assert all(item["duration_seconds"] > 0.0 for item in strategy.diagnostics)
