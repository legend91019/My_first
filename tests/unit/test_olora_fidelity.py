from types import SimpleNamespace

import pytest
import torch

from sfor_cl.methods.base_svd import BaseSvdStrategy
from sfor_cl.methods.n_lora import NLoraStrategy
from sfor_cl.methods.olora import olora_penalty
from sfor_cl.models.adapters import PeftLoraHandle
from sfor_cl.models.task_blocks import BlockSpan
from tests.unit.test_task_blocks import _Layer, _Model


def test_olora_penalty_matches_official_absolute_gram() -> None:
    historical = torch.tensor([[1.0, -2.0]])
    current = torch.tensor([[3.0, 4.0]])

    assert olora_penalty(historical, current).item() == 5.0


def test_n_lora_penalizes_only_scaled_current_effective_update() -> None:
    layer = _Layer(rank=2)
    model = _Model(layer)
    handle = PeftLoraHandle("block.q_proj", layer)
    with torch.no_grad():
        handle.a.copy_(torch.tensor([[100.0, 100.0], [1.0, 2.0]]))
        handle.b.copy_(torch.tensor([[100.0, 3.0], [100.0, 4.0]]))
    strategy = NLoraStrategy(l1_weight=0.1, base_rank=1)
    strategy.block_manager.spans[handle.name] = [
        BlockSpan(0, 1, 0),
        BlockSpan(1, 2, 1),
    ]

    value = strategy.augment_loss(
        torch.tensor(0.0), SimpleNamespace(model=model, task_index=1)
    )

    assert value.item() == pytest.approx(4.2)


def test_projected_lora_projects_only_a_gradient() -> None:
    layer = _Layer(rank=1)
    model = _Model(layer)
    handle = PeftLoraHandle("block.q_proj", layer)
    with torch.no_grad():
        handle.a.fill_(1.0)
        handle.b.fill_(1.0)
    context = SimpleNamespace(
        task_index=1,
        model=model,
        method_data={"projectors": {handle.name: torch.diag(torch.tensor([0.0, 1.0]))}},
    )
    strategy = BaseSvdStrategy()
    strategy.before_task(context)
    (handle.b @ handle.a).sum().backward()
    original_a = handle.a.grad.detach().clone()
    original_b = handle.b.grad.detach().clone()

    strategy.project_gradients(context)

    torch.testing.assert_close(
        handle.a.grad, original_a @ context.method_data["projectors"][handle.name]
    )
    torch.testing.assert_close(handle.b.grad, original_b)
    assert torch.count_nonzero(handle.b.grad).item() > 0
