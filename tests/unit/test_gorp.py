from types import SimpleNamespace

import pytest
import torch

from sfor_cl.config.schema import MethodConfig, RootConfig, TrainerConfig
from sfor_cl.config.validate import ConfigError, validate_config
from sfor_cl.methods.gorp import (
    GorpStrategy,
    basis_from_moment,
    project_a,
    project_b,
    project_full,
)
from sfor_cl.methods.registry import create_method
from sfor_cl.models.adapters import PeftLoraHandle
from sfor_cl.training.gorp_adamw import GorpAdamW
from tests.unit.test_sd_lora import TinyPeftLayer


def test_gorp_projects_full_and_factor_gradients() -> None:
    left = torch.tensor([[1.0], [0.0]])
    right = torch.tensor([[1.0], [0.0]])
    full = torch.ones(2, 2)
    a = torch.ones(1, 2)
    b = torch.ones(2, 1)

    assert torch.equal(
        project_full(full, left, right), torch.tensor([[0.0, 1.0], [1.0, 1.0]])
    )
    assert torch.equal(project_a(a, right), torch.tensor([[0.0, 1.0]]))
    assert torch.equal(project_b(b, left), torch.tensor([[0.0], [1.0]]))


def test_gorp_adamw_exposes_exact_first_moment_only_after_update() -> None:
    parameter = torch.nn.Parameter(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
    optimizer = GorpAdamW([parameter], lr=0.1)

    with pytest.raises(RuntimeError, match="first moment"):
        optimizer.first_moment(parameter)
    parameter.grad = torch.ones_like(parameter)
    optimizer.step()

    assert optimizer.first_moment(parameter) is optimizer.state[parameter]["exp_avg"]


def test_gorp_basis_uses_smallest_energy_rank() -> None:
    basis = basis_from_moment(torch.diag(torch.tensor([3.0, 1.0])), energy=0.9)

    assert basis.rank == 1
    torch.testing.assert_close(basis.left.abs(), torch.tensor([[1.0], [0.0]]))


def test_gorp_basis_repairs_numerically_imprecise_svd(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_svd = torch.linalg.svd

    def imprecise_svd(
        values: torch.Tensor, **kwargs: object
    ) -> tuple[torch.Tensor, ...]:
        left, singular, vh = original_svd(values, **kwargs)
        left[:, 0].mul_(1.001)
        vh[0].mul_(1.001)
        return left, singular, vh

    monkeypatch.setattr(torch.linalg, "svd", imprecise_svd)

    basis = basis_from_moment(torch.diag(torch.tensor([3.0, 1.0])), energy=0.9)

    torch.testing.assert_close(basis.left.T @ basis.left, torch.eye(basis.rank))


def test_gorp_projects_low_precision_gradients_with_float32_bases() -> None:
    left = torch.tensor([[1.0], [0.0]], dtype=torch.float32)
    right = torch.tensor([[1.0], [0.0]], dtype=torch.float32)
    full = torch.ones(2, 2, dtype=torch.bfloat16)
    a = torch.ones(1, 2, dtype=torch.bfloat16)
    b = torch.ones(2, 1, dtype=torch.bfloat16)

    assert project_full(full, left, right).dtype == torch.bfloat16
    assert project_a(a, right).dtype == torch.bfloat16
    assert project_b(b, left).dtype == torch.bfloat16


def test_gorp_is_registered_and_requires_q_v_targets() -> None:
    strategy = create_method("gorp", MethodConfig(name="gorp"))
    assert isinstance(strategy, GorpStrategy)
    assert strategy.energy == pytest.approx(0.95)

    config = RootConfig(
        method=MethodConfig(name="gorp", target_modules=("q_proj",))
    )
    with pytest.raises(ConfigError, match="Q/V"):
        validate_config(config)


def test_gorp_tracks_base_weight_and_rejects_missing_moment() -> None:
    layer = TinyPeftLayer(rank=1)
    model = torch.nn.Module()
    model.q_proj = layer
    model.mlp = _GorpMlp()
    strategy = GorpStrategy(energy=0.9, rank=1)
    context = SimpleNamespace(task_index=0, model=model, method_data={})

    strategy.before_task(context)
    handle = PeftLoraHandle("q_proj", layer)
    assert not handle.base_weight.requires_grad
    assert handle.a.requires_grad
    assert handle.b.requires_grad
    optimizer = strategy.build_optimizer(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        TrainerConfig(precision="fp32"),
    )
    context.optimizer = optimizer

    with pytest.raises(RuntimeError, match="first moment"):
        strategy.after_task(context)


class _GorpMlp(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gate_proj = torch.nn.Linear(2, 2, bias=False)


class _GorpBlock(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = TinyPeftLayer(rank=1)
        self.v_proj = TinyPeftLayer(rank=1)
        self.mlp = _GorpMlp()


class _GorpModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([_GorpBlock()])


def test_gorp_freezes_qv_base_and_trains_only_current_lora_and_gate_proj() -> None:
    model = _GorpModel()
    strategy = GorpStrategy(energy=0.9, rank=1)
    context = SimpleNamespace(task_index=0, model=model, method_data={})

    strategy.before_task(context)

    trainable = {
        name for name, parameter in model.named_parameters() if parameter.requires_grad
    }
    assert not PeftLoraHandle(
        "model.layers.0.q_proj", model.model.layers[0].q_proj
    ).base_weight.requires_grad
    assert trainable == {
        "model.layers.0.q_proj.lora_A.default.weight",
        "model.layers.0.q_proj.lora_B.default.weight",
        "model.layers.0.v_proj.lora_A.default.weight",
        "model.layers.0.v_proj.lora_B.default.weight",
        "model.layers.0.mlp.gate_proj.weight",
    }
    assert context.method_data["gorp_trainable_parameters"]["qv_base"] == 0
    assert context.method_data["gorp_trainable_parameters"]["gate_proj"] == 4


def test_gorp_rank_grows_by_one_current_block_per_task() -> None:
    model = _GorpModel()
    strategy = GorpStrategy(energy=0.9, rank=1)
    context = SimpleNamespace(model=model, method_data={})

    for task_index in range(4):
        context.task_index = task_index
        strategy.before_task(context)
        handle = PeftLoraHandle("model.layers.0.q_proj", model.model.layers[0].q_proj)
        assert handle.a.shape[0] == task_index + 1
        assert len(strategy.block_manager.spans["model.layers.0.q_proj"]) == (
            task_index + 1
        )
        strategy.after_task(context)


def test_gorp_uses_one_sided_left_basis_projection() -> None:
    basis = basis_from_moment(torch.diag(torch.tensor([3.0, 1.0])), energy=0.9)
    gradient = torch.ones(2, 2)

    projected = gradient - basis.left @ (basis.left.T @ gradient)

    assert not hasattr(basis, "right")
    assert torch.equal(projected, torch.tensor([[0.0, 0.0], [1.0, 1.0]]))
