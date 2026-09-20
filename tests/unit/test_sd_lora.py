import pytest
import torch
import torch.nn.functional as functional
from torch import nn

from sfor_cl.methods.sd_lora import SdLoraStrategy
from sfor_cl.models.adapters import PeftLoraHandle
from sfor_cl.models.block_mixture import (
    BlockMixtureController,
    sd_mixture_delta,
)
from sfor_cl.models.task_blocks import BlockSpan


def test_sd_lora_normalizes_historical_directions_but_not_current_block() -> None:
    x = torch.tensor([[1.0, 2.0]])
    old_a = torch.tensor([[3.0, 0.0]])
    old_b = torch.tensor([[4.0], [0.0]])
    new_a = torch.tensor([[0.0, 1.0]])
    new_b = torch.tensor([[0.0], [2.0]])

    actual = sd_mixture_delta(
        x,
        [(old_a, old_b, torch.tensor(0.8))],
        (new_a, new_b, torch.tensor(0.8)),
        scale=2.0,
    )

    old = 0.8 * functional.linear(functional.linear(x, old_a), old_b) / 12.0
    new = 0.8 * functional.linear(functional.linear(x, new_a), new_b)
    assert torch.allclose(actual, 2.0 * (old + new))


class TinyPeftLayer(nn.Module):
    def __init__(self, rank: int = 2) -> None:
        super().__init__()
        self.base_layer = nn.Linear(2, 2, bias=False)
        self.lora_A = nn.ModuleDict({"default": nn.Linear(2, rank, bias=False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(rank, 2, bias=False)})
        self.lora_dropout = nn.ModuleDict({"default": nn.Dropout(0.0)})
        self.r = {"default": rank}
        self.lora_alpha = {"default": 4}
        self.scaling = {"default": 2.0}

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        dropped = self.lora_dropout["default"](values)
        delta = self.lora_B["default"](self.lora_A["default"](dropped))
        return self.base_layer(values) + delta * self.scaling["default"]


def test_block_mixture_forward_hook_matches_manual_delta_and_registers_gates() -> None:
    layer = TinyPeftLayer(rank=2)
    handle = PeftLoraHandle("block.q_proj", layer)
    spans = [BlockSpan(0, 1, 0), BlockSpan(1, 2, 1)]
    with torch.no_grad():
        layer.base_layer.weight.copy_(torch.eye(2))
        handle.a.copy_(torch.tensor([[3.0, 0.0], [0.0, 1.0]]))
        handle.b.copy_(torch.tensor([[4.0, 0.0], [0.0, 2.0]]))
    controller = BlockMixtureController(
        handle,
        spans,
        historical_gates=[torch.tensor(0.8)],
        current_gate=torch.tensor(0.8),
    )
    layer.add_module("sd_lora_mixture", controller)
    controller.install()
    values = torch.tensor([[1.0, 2.0]])

    output = layer(values)
    expected = layer.base_layer(values) + sd_mixture_delta(
        values,
        [(handle.a[:1], handle.b[:, :1], controller.historical_gates[0])],
        (handle.a[1:], handle.b[:, 1:], controller.current_gate),
        scale=2.0,
    )

    torch.testing.assert_close(output, expected)
    named = dict(layer.named_parameters())
    assert named["sd_lora_mixture.historical_gates.0"].item() == pytest.approx(0.8)
    assert named["sd_lora_mixture.current_gate"].item() == pytest.approx(0.8)
    state = controller.gate_state()
    assert state["historical_gates"][0].item() == pytest.approx(0.8)
    assert state["current_gate"].item() == pytest.approx(0.8)


def test_promoting_current_block_preserves_the_layer_function() -> None:
    layer = TinyPeftLayer(rank=1)
    handle = PeftLoraHandle("block.q_proj", layer)
    spans = [BlockSpan(0, 1, 0)]
    with torch.no_grad():
        layer.base_layer.weight.copy_(torch.eye(2))
        handle.a.copy_(torch.tensor([[3.0, 0.0]]))
        handle.b.copy_(torch.tensor([[4.0], [1.0]]))
    controller = BlockMixtureController(
        handle,
        spans,
        historical_gates=[],
        current_gate=torch.tensor(0.8),
    )
    layer.add_module("sd_lora_mixture", controller)
    controller.install()
    values = torch.tensor([[1.0, 2.0]])

    before = layer(values).detach().clone()
    controller.promote_current()
    after = layer(values).detach().clone()

    torch.testing.assert_close(after, before)


def test_promoted_and_restored_historical_gates_are_frozen() -> None:
    layer = TinyPeftLayer(rank=2)
    handle = PeftLoraHandle("block.q_proj", layer)
    controller = BlockMixtureController(
        handle,
        [BlockSpan(0, 1, 0), BlockSpan(1, 2, 1)],
        historical_gates=[torch.tensor(0.7)],
        current_gate=torch.tensor(0.8),
    )

    assert not controller.historical_gates[0].requires_grad
    assert controller.current_gate.requires_grad

    controller.promote_current()

    assert all(not gate.requires_grad for gate in controller.historical_gates)


def test_sd_lora_strategy_gate_state_round_trips_before_model_rebuild() -> None:
    state = {
        "base_rank": 2,
        "gate_initial": 0.8,
        "block_spans": {"block.q_proj": [BlockSpan(0, 2, 0)]},
        "gates": {
            "block.q_proj": {
                "historical_gates": [],
                "current_gate": torch.tensor(0.73),
            }
        },
    }

    restored = SdLoraStrategy()
    restored.load_state_dict(state)

    assert restored.base_rank == 2
    assert restored.block_manager.spans == state["block_spans"]
    assert restored._restored_gates["block.q_proj"][
        "current_gate"
    ].item() == pytest.approx(0.73)
