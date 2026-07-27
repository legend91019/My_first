from types import SimpleNamespace

import torch
from torch import nn

from sfor_cl.methods.sd_lora import SdLoraStrategy
from sfor_cl.models.adapters import PeftLoraHandle
from tests.unit.test_sd_lora import TinyPeftLayer


class _TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.block = nn.Module()
        self.block.q_proj = TinyPeftLayer(rank=1)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.block.q_proj(values)


def test_sd_lora_two_task_step_trains_current_block_and_gates_only() -> None:
    model = _TinyModel()
    strategy = SdLoraStrategy(base_rank=1, gate_initial=0.8)
    context = SimpleNamespace(task_index=0, model=model, method_data={})
    strategy.before_task(context)
    first = PeftLoraHandle("block.q_proj", model.block.q_proj)
    with torch.no_grad():
        first.a.fill_(1.0)
        first.b.fill_(1.0)
    strategy.after_task(context)
    historical_a = first.a.detach().clone()
    historical_b = first.b.detach().clone()

    context.task_index = 1
    strategy.before_task(context)
    current = PeftLoraHandle("block.q_proj", model.block.q_proj)
    with torch.no_grad():
        current.a[1:].fill_(1.0)
        current.b[:, 1:].fill_(1.0)
    optimizer = torch.optim.SGD(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=0.1,
    )
    loss = model(torch.tensor([[1.0, 2.0]])).sum()
    loss.backward()

    assert torch.equal(current.a.grad[:1], torch.zeros_like(current.a.grad[:1]))
    assert torch.equal(
        current.b.grad[:, :1], torch.zeros_like(current.b.grad[:, :1])
    )
    assert torch.count_nonzero(current.a.grad[1:]).item() > 0
    assert torch.count_nonzero(current.b.grad[:, 1:]).item() > 0
    controller = strategy.controllers["block.q_proj"]
    assert controller.historical_gates[0].grad.abs().item() > 0
    assert controller.current_gate.grad.abs().item() > 0
    optimizer.step()

    assert torch.equal(current.a[:1], historical_a)
    assert torch.equal(current.b[:, :1], historical_b)
    strategy.after_task(context)
