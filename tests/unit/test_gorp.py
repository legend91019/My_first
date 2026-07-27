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
    torch.testing.assert_close(basis.right.abs(), torch.tensor([[1.0], [0.0]]))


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
    torch.testing.assert_close(basis.right.T @ basis.right, torch.eye(basis.rank))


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
    strategy = GorpStrategy(energy=0.9)
    context = SimpleNamespace(task_index=0, model=model, method_data={})

    strategy.before_task(context)
    handle = PeftLoraHandle("q_proj", layer)
    assert handle.base_weight.requires_grad
    assert handle.a.requires_grad
    assert handle.b.requires_grad
    optimizer = strategy.build_optimizer(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        TrainerConfig(precision="fp32"),
    )
    context.optimizer = optimizer

    with pytest.raises(RuntimeError, match="first moment"):
        strategy.after_task(context)
