from types import SimpleNamespace

import pytest
import torch
from torch import nn

from sfor_cl.config.schema import MethodConfig
from sfor_cl.methods.bsr import BsrStrategy
from sfor_cl.methods.effective_bsr import EffectiveUpdateBsrStrategy
from sfor_cl.methods.provenance import MAIN_PROVENANCE, MECHANISM_PROVENANCE
from sfor_cl.methods.registry import create_method
from sfor_cl.methods.sfor import SforStrategy
from sfor_cl.training.runner import requires_feature_collector
from tests.unit.test_sd_lora import TinyPeftLayer


class _Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = TinyPeftLayer(rank=1)


def _task_two_context(strategy):
    model = _Model()
    context = SimpleNamespace(task_index=0, model=model, method_data={})
    strategy.before_task(context)
    with torch.no_grad():
        for handle in strategy._handles(context):
            handle.a.fill_(1.0)
            handle.b.fill_(1.0)
    strategy.after_task(context)
    context.task_index = 1
    context.method_data["projectors"] = {
        handle.name: torch.diag(torch.tensor([1.0, 0.0]))
        for handle in strategy._handles(context)
    }
    strategy.before_task(context)
    return context


def test_projected_wrp_keeps_b_trainable_and_retracts_a() -> None:
    strategy = create_method(
        "projected_lora_wrp", MethodConfig(name="projected_lora_wrp", rank=1)
    )
    assert isinstance(strategy, SforStrategy)
    assert strategy.freeze_b is False
    assert strategy.gradient_projection is True
    assert strategy.wrp is True
    context = _task_two_context(strategy)
    handle = strategy._handles(context)[0]
    assert handle.b.requires_grad
    strategy.before_optimizer_step(context)
    with torch.no_grad():
        handle.a.add_(torch.tensor([[2.0, 3.0]]))
        handle.b.add_(1.0)
    strategy.after_optimizer_step(context)

    assert handle.a[0, 1].item() == pytest.approx(1.0)
    assert strategy.last_wrp_violations[handle.name][0] > 0.0
    assert strategy.last_wrp_violations[handle.name][1] == pytest.approx(0.0)
    strategy.after_task(context)


def test_projected_wrp_projects_a_gradient_when_b_is_trainable() -> None:
    strategy = create_method(
        "projected_lora_wrp", MethodConfig(name="projected_lora_wrp", rank=1)
    )
    context = _task_two_context(strategy)
    handle = strategy._handles(context)[0]
    handle.a.grad = torch.tensor([[2.0, 3.0]])

    strategy.project_gradients(context)

    torch.testing.assert_close(handle.a.grad, torch.tensor([[2.0, 0.0]]))


def test_projected_freeze_b_disables_wrp() -> None:
    strategy = create_method(
        "projected_lora_freeze_b",
        MethodConfig(name="projected_lora_freeze_b", rank=1),
    )
    assert isinstance(strategy, SforStrategy)
    assert strategy.freeze_b is True
    assert strategy.gradient_projection is True
    assert strategy.wrp is False
    context = _task_two_context(strategy)
    handle = strategy._handles(context)[0]

    assert not handle.b.requires_grad
    before = handle.a.detach().clone()
    strategy.before_optimizer_step(context)
    with torch.no_grad():
        handle.a.add_(torch.tensor([[2.0, 3.0]]))
    strategy.after_optimizer_step(context)

    torch.testing.assert_close(handle.a, before + torch.tensor([[2.0, 3.0]]))
    assert strategy.last_wrp_violations == {}


def test_olora_wrp_diagnostic_has_no_effective_bsr_loss() -> None:
    strategy = create_method(
        "olora_wrp_diagnostic",
        MethodConfig(name="olora_wrp_diagnostic", rank=1),
    )

    assert isinstance(strategy, BsrStrategy)
    assert not isinstance(strategy, EffectiveUpdateBsrStrategy)
    assert strategy.mode == "task_block"
    assert strategy.host.__class__.__name__ == "OLoraStrategy"


def test_new_methods_are_feature_collector_eligible_and_paper_labeled() -> None:
    assert requires_feature_collector("projected_lora_wrp")
    assert requires_feature_collector("projected_lora_freeze_b")
    assert requires_feature_collector("olora_wrp_diagnostic")
    assert MAIN_PROVENANCE["sfor"].label == "SFOR"
    assert MECHANISM_PROVENANCE["projected_lora_wrp"].label == (
        "Projected LoRA + WRP"
    )
    assert MECHANISM_PROVENANCE["projected_lora_freeze_b"].label == (
        "Projected LoRA + Freeze-B"
    )
    assert MECHANISM_PROVENANCE["olora_wrp_diagnostic"].label == (
        "O-LoRA + WRP (diagnostic)"
    )
