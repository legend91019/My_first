import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from sfor_cl.methods.ewc import EwcState, EwcStrategy
from sfor_cl.methods.lwf import (
    LwfStrategy,
    masked_token_kl,
    teacher_forward,
)
from sfor_cl.methods.replay import ReplayMemory
from sfor_cl.training.replay_dataset import FixedBudgetReplayDataset
from sfor_cl.training.runner import estimate_diagonal_fisher


def test_replay_replaces_exactly_five_percent_without_changing_length() -> None:
    current = [{"id": index} for index in range(2000)]
    memory = [{"id": 10_000 + index} for index in range(500)]

    mixed = FixedBudgetReplayDataset(current, memory, 0.05, 42, 1)

    assert len(mixed) == 2000
    assert mixed.replacement_count == 100
    assert len(mixed.replacement_indices) == 100
    assert sum(row["id"] >= 10_000 for row in mixed) == 100


def test_replay_replacement_and_reservoir_resume_are_deterministic() -> None:
    current = [{"id": index} for index in range(20)]
    memory = [{"id": 100 + index} for index in range(5)]
    assert list(FixedBudgetReplayDataset(current, memory, 0.2, 7, 2)) == list(
        FixedBudgetReplayDataset(current, memory, 0.2, 7, 2)
    )

    first = ReplayMemory(capacity=3, seed=7)
    for index in range(8):
        first.add("task_a", {"id": index})
    restored = ReplayMemory(capacity=3, seed=99)
    restored.load_state_dict(first.state_dict())
    for index in range(8, 16):
        first.add("task_b", {"id": index})
        restored.add("task_b", {"id": index})
    assert restored.state_dict() == first.state_dict()


def test_ewc_uses_lambda_over_two_and_records_examples() -> None:
    state = EwcState(
        means={"p": np.array([0.0], np.float32)},
        fisher={"p": np.array([2.0], np.float32)},
        sample_count=100,
    )
    strategy = EwcStrategy(weight=10.0)
    strategy.states = [state]

    value = strategy.torch_penalty({"p": torch.tensor([3.0])})

    assert value.item() == pytest.approx(90.0)
    assert strategy.state_dict()["states"][0]["sample_count"] == 100


class _FisherModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(2.0))

    def forward(self, input_ids: torch.Tensor) -> SimpleNamespace:
        return SimpleNamespace(loss=(input_ids * self.weight).sum())


def test_ewc_fisher_counts_examples_not_batches_and_stops_at_budget() -> None:
    model = _FisherModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    batches = (
        {"input_ids": torch.tensor([1.0, 2.0])},
        {"input_ids": torch.tensor([3.0, 4.0])},
    )

    state = estimate_diagonal_fisher(
        model,
        batches,
        optimizer,
        sample_budget=3,
        device=torch.device("cpu"),
    )

    assert state.sample_count == 3
    assert state.fisher["weight"].item() == pytest.approx(14.0 / 3.0)
    assert state.means["weight"].item() == pytest.approx(2.0)


class _TeacherModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(2.0))
        self.forward_modes: list[tuple[bool, bool]] = []

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        self.forward_modes.append((self.training, torch.is_grad_enabled()))
        return input_ids * self.weight


def test_lwf_clones_teacher_runs_eval_no_grad_masks_and_records_diagnostics() -> None:
    model = _TeacherModel()
    strategy = LwfStrategy(temperature=2.0, weight=0.5)
    context = SimpleNamespace(task_index=1, model=model, method_data={})
    strategy.before_task(context)
    with torch.no_grad():
        model.weight.fill_(9.0)
    assert strategy.teacher_parameters["weight"].item() == 2.0

    output = teacher_forward(
        model,
        strategy.teacher_parameters,
        {"input_ids": torch.tensor([3.0])},
    )
    assert output.item() == 6.0
    assert model.forward_modes == [(False, False)]
    assert model.training

    student = torch.tensor([[[1.0, 0.0], [100.0, -100.0], [0.0, 1.0]]])
    teacher = torch.tensor([[[1.0, 0.0], [-100.0, 100.0], [0.0, 1.0]]])
    labels = torch.tensor([[-100, 1, -100]])
    assert masked_token_kl(student, teacher, labels, 2.0).item() == pytest.approx(
        0.0, abs=1e-6
    )

    context.method_data["distillation_loss"] = lambda temperature: torch.tensor(2.0)
    strategy.augment_loss(torch.tensor(4.0), context)
    strategy.augment_loss(torch.tensor(2.0), context)
    strategy.after_optimizer_step(context)
    diagnostics = context.method_data["lwf_diagnostics"]
    assert len(diagnostics) == 1
    assert diagnostics[0].ce == pytest.approx(3.0)
    assert diagnostics[0].raw_kl == pytest.approx(2.0)
    assert diagnostics[0].weighted_kl == pytest.approx(1.0)
    assert diagnostics[0].ratio == pytest.approx(1.0 / 3.0)
    assert all(math.isfinite(value) for value in diagnostics[0].values())

    from sfor_cl.training import runner

    summarize = runner._lwf_loss_components
    assert summarize(diagnostics) == pytest.approx(
        {
            "raw_kl": 2.0,
            "weighted_kl": 1.0,
            "total": 4.0,
            "weighted_kl_to_ce": 1.0 / 3.0,
        }
    )
