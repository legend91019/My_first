from types import SimpleNamespace

import pytest
import torch
from torch import nn

from sfor_cl.config.schema import MethodConfig, RootConfig
from sfor_cl.config.validate import ConfigError, validate_config
from sfor_cl.methods import cl_lora
from sfor_cl.methods.cl_lora import (
    ClLoraStrategy,
    shared_gradient_weights,
    split_transformer_layers,
)
from sfor_cl.methods.lwf import teacher_forward
from sfor_cl.methods.registry import create_method
from sfor_cl.models.adapters import PeftLoraHandle
from tests.unit.test_sd_lora import TinyPeftLayer


def test_cl_lora_splits_depth_into_shared_and_specific_halves() -> None:
    names = tuple(f"model.layers.{index}.self_attn.q_proj" for index in range(8))

    general, specific = split_transformer_layers(names)

    assert general == names[:4]
    assert specific == names[4:]


def test_cl_lora_sorts_layer_depths_before_an_odd_split() -> None:
    names = (
        "model.layers.10.self_attn.v_proj",
        "model.layers.1.self_attn.v_proj",
        "model.layers.1.self_attn.q_proj",
    )

    general, specific = split_transformer_layers(names)

    assert general == (
        "model.layers.1.self_attn.q_proj",
        "model.layers.1.self_attn.v_proj",
    )
    assert specific == ("model.layers.10.self_attn.v_proj",)


def test_cl_lora_importance_weights_are_row_normalized() -> None:
    previous_b = torch.tensor([[3.0, 4.0], [0.0, 2.0]])

    weights = shared_gradient_weights(previous_b)

    assert weights.mean().item() == pytest.approx(1.0)
    assert torch.all(weights > 0)


def test_cl_lora_is_registered_with_official_configuration_defaults() -> None:
    config = MethodConfig(name="cl_lora")

    strategy = create_method("cl_lora", config)

    assert isinstance(strategy, ClLoraStrategy)
    assert strategy.temperature == pytest.approx(2.0)
    assert strategy.kd_weight == pytest.approx(5.0)
    assert strategy.specific_orthogonality_weight == pytest.approx(1e-4)
    validate_config(RootConfig(method=config))


def test_cl_lora_requires_q_and_v_targets() -> None:
    config = RootConfig(
        method=MethodConfig(name="cl_lora", target_modules=("q_proj",))
    )

    with pytest.raises(ConfigError, match="Q/V"):
        validate_config(config)


class _Attention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = TinyPeftLayer(rank=1)
        self.v_proj = TinyPeftLayer(rank=1)


class _Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = _Attention()


class _ClModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_Block(), _Block()])

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        result = values
        for block in self.model.layers:
            result = block.self_attn.q_proj(result) + block.self_attn.v_proj(result)
        return result


def test_cl_lora_builds_shared_specific_topology_and_composes_one_backward() -> None:
    model = _ClModel()
    strategy = ClLoraStrategy(rank=1, seed=7)
    context = SimpleNamespace(task_index=0, model=model, method_data={})
    strategy.before_task(context)
    general = PeftLoraHandle(
        "model.layers.0.self_attn.q_proj", model.model.layers[0].self_attn.q_proj
    )
    specific = PeftLoraHandle(
        "model.layers.1.self_attn.q_proj", model.model.layers[1].self_attn.q_proj
    )
    assert not general.a.requires_grad
    assert general.b.requires_grad
    torch.testing.assert_close(general.a @ general.a.T, torch.eye(1))
    assert specific.a.requires_grad and specific.b.requires_grad
    assert strategy.component_bank.current is not None
    torch.testing.assert_close(
        strategy.component_bank.mixture_weights(), torch.ones(1)
    )
    with torch.no_grad():
        for handle in strategy.specific_handles(model):
            handle.a.fill_(1.0)
            handle.b.fill_(1.0)
        general.b.fill_(1.0)
    strategy.after_task(context)

    context.task_index = 1
    strategy.before_task(context)
    assert strategy.teacher_parameters
    assert strategy.component_bank.current is not None
    assert len(strategy.component_bank.historical) == 1
    assert not strategy.component_bank.historical[0].requires_grad
    torch.testing.assert_close(
        strategy.component_bank.mixture_weights(), torch.full((2,), 0.5)
    )
    general = PeftLoraHandle(
        "model.layers.0.self_attn.q_proj", model.model.layers[0].self_attn.q_proj
    )
    specific = PeftLoraHandle(
        "model.layers.1.self_attn.q_proj", model.model.layers[1].self_attn.q_proj
    )
    teacher_b = strategy.teacher_parameters[
        "model.layers.0.self_attn.q_proj.lora_B.default.weight"
    ]
    torch.testing.assert_close(teacher_b, general.b)
    with torch.no_grad():
        specific.a[1:].fill_(1.0)
        specific.b[:, 1:].fill_(1.0)
    context.method_data["distillation_loss"] = lambda temperature: (
        general.b.square().sum()
    )
    loss = model(torch.tensor([[1.0, 2.0]])).sum()
    task_gradient = torch.autograd.grad(loss, general.b, retain_graph=True)[0]
    strategy.backward(loss, context, divisor=1)

    assert general.b.grad is not None
    torch.testing.assert_close(general.b.grad, task_gradient + 10.0)
    assert specific.a.grad is not None
    assert specific.b.grad is not None
    assert strategy.component_bank.current.grad is not None
    state = strategy.state_dict()
    restored = ClLoraStrategy(rank=1)
    restored.load_state_dict(state)
    assert restored.state_dict()["specific_spans"] == state["specific_spans"]


def test_cl_lora_teacher_snapshot_precedes_new_random_task_block() -> None:
    model = _ClModel()
    strategy = ClLoraStrategy(rank=1, seed=7)
    context = SimpleNamespace(task_index=0, model=model, method_data={})
    strategy.before_task(context)
    specific = PeftLoraHandle(
        "model.layers.1.self_attn.q_proj", model.model.layers[1].self_attn.q_proj
    )
    with torch.no_grad():
        specific.a.fill_(0.25)
        specific.b.fill_(0.5)
    strategy.after_task(context)
    expected_a = specific.a.detach().clone()

    context.task_index = 1
    strategy.before_task(context)

    teacher_a = strategy.teacher_parameters[
        "model.layers.1.self_attn.q_proj.lora_A.default.weight"
    ]
    assert teacher_a.shape == expected_a.shape
    torch.testing.assert_close(teacher_a, expected_a)


def test_cl_lora_teacher_forward_matches_previous_function_after_expansion() -> None:
    model = _ClModel()
    strategy = ClLoraStrategy(rank=1, seed=7)
    context = SimpleNamespace(task_index=0, model=model, method_data={})
    strategy.before_task(context)
    with torch.no_grad():
        for block in model.model.layers:
            block.self_attn.q_proj.base_layer.weight.zero_()
            block.self_attn.v_proj.base_layer.weight.zero_()
            block.self_attn.q_proj.lora_A["default"].weight.zero_()
            block.self_attn.q_proj.lora_B["default"].weight.zero_()
            block.self_attn.v_proj.lora_A["default"].weight.zero_()
            block.self_attn.v_proj.lora_B["default"].weight.zero_()
        model.model.layers[0].self_attn.q_proj.base_layer.weight.copy_(torch.eye(2))
        specific = model.model.layers[1].self_attn.q_proj
        specific.lora_A["default"].weight.copy_(torch.tensor([[1.0, 0.0]]))
        specific.lora_B["default"].weight.copy_(torch.tensor([[1.0], [0.0]]))
    values = torch.tensor([[2.0, 3.0]])
    expected = model(values).detach()
    strategy.after_task(context)

    context.task_index = 1
    strategy.before_task(context)
    actual = teacher_forward(model, strategy.teacher_parameters, {"values": values})

    torch.testing.assert_close(actual, expected)


def test_cl_lora_component_weights_are_normalized_and_bounded() -> None:
    model = _ClModel()
    strategy = ClLoraStrategy(rank=1, seed=7)
    context = SimpleNamespace(task_index=0, model=model, method_data={})
    strategy.before_task(context)
    strategy.after_task(context)
    context.task_index = 1
    strategy.before_task(context)

    assert strategy.component_bank is not None
    weights = strategy.component_bank.mixture_weights()
    assert torch.all(weights >= 0)
    torch.testing.assert_close(weights.sum(), torch.tensor(1.0))


def test_cl_lora_hidden_distillation_updates_current_specific_component() -> None:
    model = _ClModel()
    strategy = ClLoraStrategy(rank=1, seed=7)
    context = SimpleNamespace(task_index=0, model=model, method_data={})
    strategy.before_task(context)
    strategy.after_task(context)
    context.task_index = 1
    strategy.before_task(context)
    specific = PeftLoraHandle(
        "model.layers.1.self_attn.q_proj", model.model.layers[1].self_attn.q_proj
    )
    current = strategy.block_manager.current(specific.name)
    with torch.no_grad():
        specific.b[:, current.start : current.stop].fill_(1.0)
    context.method_data["distillation_loss"] = lambda temperature: specific.b[
        :, current.start : current.stop
    ].square().sum()
    loss = model(torch.tensor([[1.0, 2.0]])).sum() * 0.0

    strategy.backward(loss, context, divisor=1)

    assert specific.b.grad is not None
    assert torch.count_nonzero(specific.b.grad[:, current.start : current.stop])


def test_cl_lora_answer_token_distillation_uses_hidden_features_not_logits() -> None:
    student_hidden = torch.tensor([[[1.0, 0.0], [3.0, 1.0], [8.0, 8.0]]])
    teacher_hidden = torch.tensor([[[2.0, 0.0], [1.0, 1.0], [0.0, 0.0]]])
    labels = torch.tensor([[-100, 5, -100]])

    loss = cl_lora.answer_token_hidden_mse(student_hidden, teacher_hidden, labels)

    assert loss.item() == pytest.approx(4.0)
