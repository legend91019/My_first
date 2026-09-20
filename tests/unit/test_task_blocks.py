import torch
from torch import nn

from sfor_cl.models.adapters import PeftLoraHandle
from sfor_cl.models.task_blocks import (
    BlockSpan,
    TaskBlockManager,
    effective_update,
)


class _Layer:
    def __init__(self, rank: int = 1) -> None:
        self.lora_A = {"default": nn.Linear(2, rank, bias=False)}
        self.lora_B = {"default": nn.Linear(rank, 2, bias=False)}
        self.r = {"default": rank}
        self.lora_alpha = {"default": 2}
        self.scaling = {"default": 2.0}


class _Model:
    def __init__(self, layer: _Layer) -> None:
        self.layer = layer

    def named_modules(self) -> list[tuple[str, object]]:
        return [("block.q_proj", self.layer)]


def _ones_initializer(a: torch.Tensor, b: torch.Tensor) -> None:
    with torch.no_grad():
        a.fill_(1.0)
        b.fill_(1.0)


def test_concatenated_blocks_equal_sum_of_effective_updates() -> None:
    layer = _Layer(rank=2)
    handle = PeftLoraHandle("block.q_proj", layer)
    with torch.no_grad():
        handle.a.copy_(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
        handle.b.copy_(torch.tensor([[5.0, 6.0], [7.0, 8.0]]))
    spans = (BlockSpan(0, 1, 0), BlockSpan(1, 2, 1))

    expected = sum(effective_update(handle, span) for span in spans)

    assert torch.equal((handle.b @ handle.a) * 2.0, expected)


def test_task_block_manager_freezes_history_bitwise() -> None:
    layer = _Layer(rank=1)
    model = _Model(layer)
    manager = TaskBlockManager()
    manager.begin_task(model, 0, 1, _ones_initializer)
    manager.begin_task(model, 1, 1, _ones_initializer)
    manager.snapshot_history(model)
    handle = PeftLoraHandle("block.q_proj", layer)
    historical_a = handle.a[:1].detach().clone()
    historical_b = handle.b[:, :1].detach().clone()

    optimizer = torch.optim.SGD((handle.a, handle.b), lr=0.1)
    (handle.b @ handle.a).sum().backward()

    assert torch.equal(handle.a.grad[:1], torch.zeros_like(handle.a.grad[:1]))
    assert torch.equal(handle.b.grad[:, :1], torch.zeros_like(handle.b.grad[:, :1]))
    assert torch.count_nonzero(handle.a.grad[1:]).item() > 0
    assert torch.count_nonzero(handle.b.grad[:, 1:]).item() > 0
    optimizer.step()
    assert torch.equal(handle.a[:1], historical_a)
    assert torch.equal(handle.b[:, :1], historical_b)
    manager.assert_history_unchanged(model)
    assert manager.current("block.q_proj") == BlockSpan(1, 2, 1)
