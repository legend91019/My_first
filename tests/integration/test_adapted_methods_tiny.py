from types import SimpleNamespace

import torch
from torch import nn

from sfor_cl.methods.cl_lora import ClLoraStrategy
from sfor_cl.methods.gorp import GorpStrategy, project_rows
from sfor_cl.methods.sd_lora import SdLoraStrategy
from sfor_cl.models.adapters import PeftLoraHandle
from sfor_cl.training.engine import ContinualEngine, EngineCallbacks, TaskRuntime
from sfor_cl.training.runner import collect_masked_task_features
from tests.unit.test_sd_lora import TinyPeftLayer


class _TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.block = nn.Module()
        self.block.q_proj = TinyPeftLayer(rank=1)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.block.q_proj(values)


class _TinyGorpModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.block = nn.Module()
        self.block.q_proj = TinyPeftLayer(rank=1)
        self.block.mlp = nn.Module()
        self.block.mlp.gate_proj = nn.Linear(2, 2, bias=False)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.block.q_proj(values) + self.block.mlp.gate_proj(values)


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
    historical_gate = controller.historical_gates[0].detach().clone()
    assert controller.historical_gates[0].grad is None
    assert controller.current_gate.grad.abs().item() > 0
    optimizer.step()

    assert torch.equal(current.a[:1], historical_a)
    assert torch.equal(current.b[:, :1], historical_b)
    assert torch.equal(controller.historical_gates[0], historical_gate)
    strategy.after_task(context)


class _FeatureModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = TinyPeftLayer(rank=1)
        self.forward_modes: list[tuple[bool, bool]] = []

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        del attention_mask, labels
        self.forward_modes.append((self.training, torch.is_grad_enabled()))
        return self.q_proj(input_ids.float())


def test_inflora_feature_pass_is_masked_bounded_eval_and_no_grad() -> None:
    model = _FeatureModel()
    dataset = [
        {
            "input_ids": torch.tensor([[1.0, 0.0], [0.0, 1.0], [99.0, 99.0]]),
            "attention_mask": torch.tensor([1, 1, 0]),
            "labels": torch.tensor([0, 0, -100]),
        }
    ]

    def collate(rows: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        return {name: torch.stack([row[name] for row in rows]) for name in rows[0]}

    features, forwards = collect_masked_task_features(
        model,
        dataset,
        collate,
        batch_size=1,
        sample_budget=2,
        device=torch.device("cpu"),
    )

    assert forwards == 1
    torch.testing.assert_close(
        torch.from_numpy(features["q_proj"]), dataset[0]["input_ids"][:2]
    )
    assert model.forward_modes == [(False, False)]
    assert model.training


class _ClAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = TinyPeftLayer(rank=1)
        self.v_proj = TinyPeftLayer(rank=1)


class _ClBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = _ClAttention()


class _TinyClModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_ClBlock(), _ClBlock()])

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        result = values
        for block in self.model.layers:
            result = block.self_attn.q_proj(result) + block.self_attn.v_proj(result)
        return result


class _CountingSgd(torch.optim.SGD):
    def __init__(self, parameters: object) -> None:
        super().__init__(parameters, lr=0.1)
        self.steps = 0

    def step(self, closure: object = None) -> object:
        self.steps += 1
        return super().step(closure)


def test_cl_lora_two_task_engine_uses_one_step_per_accumulation_group() -> None:
    model = _TinyClModel()
    strategy = ClLoraStrategy(rank=1, seed=7)
    optimizers: list[_CountingSgd] = []

    def build_runtime(context: object, planned_steps: int) -> TaskRuntime:
        optimizer = _CountingSgd(
            parameter
            for parameter in context.model.parameters()
            if parameter.requires_grad
        )
        optimizers.append(optimizer)
        return TaskRuntime(optimizer, _NoOpScheduler(), planned_steps)

    def loss(task: str, batch: object) -> torch.Tensor:
        del task, batch
        result = model(torch.tensor([[1.0, 2.0]])).sum()
        if engine.context.task_index > 0:
            general_b = PeftLoraHandle(
                "model.layers.0.self_attn.q_proj",
                model.model.layers[0].self_attn.q_proj,
            ).b
            engine.context.method_data["distillation_loss"] = (
                lambda temperature: general_b.square().sum()
            )
        return result

    callbacks = EngineCallbacks(
        batches=lambda task, epoch: (None, None),
        planned_steps=lambda task: 1,
        build_task_runtime=build_runtime,
        loss=loss,
        save_stage=lambda context: None,
        evaluate_stage=lambda context: None,
    )
    engine = ContinualEngine(
        tasks=("task_a", "task_b"),
        strategy=strategy,
        callbacks=callbacks,
        accumulation=2,
        epochs=1,
        model=model,
    )

    context = engine.run()

    assert [optimizer.steps for optimizer in optimizers] == [1, 1]
    assert context.sequence_optimizer_step == 2


class _NoOpScheduler:
    def step(self) -> None:
        pass


def test_gorp_consolidates_first_moment_and_projects_all_qv_gradients() -> None:
    model = _TinyGorpModel()
    strategy = GorpStrategy(energy=0.9, rank=1)
    context = SimpleNamespace(task_index=0, model=model, method_data={})
    trainer = SimpleNamespace(
        learning_rate=0.1,
        beta1=0.9,
        beta2=0.999,
        epsilon=1e-8,
        weight_decay=0.0,
    )
    strategy.before_task(context)
    optimizer = strategy.build_optimizer(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        trainer,
    )
    context.optimizer = optimizer
    model(torch.tensor([[1.0, 2.0]])).sum().backward()
    optimizer.step()
    strategy.after_task(context)

    assert strategy.rep_mats["block.q_proj.loranew_A.default.weight"].shape[1] > 0
    assert context.method_data["gorp_svd"][0]["count"] == 2
    assert context.method_data["gorp_trainable_parameters"]["qv_base"] == 0
    assert context.method_data["gorp_trainable_parameters"]["gate_proj"] == 4

    context.task_index = 1
    strategy.before_task(context)
    optimizer = strategy.build_optimizer(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        trainer,
    )
    context.optimizer = optimizer
    optimizer.zero_grad()
    model(torch.tensor([[2.0, 1.0]])).sum().backward()
    handle = PeftLoraHandle("block.q_proj", model.block.q_proj)
    a_basis = strategy.rep_mats["block.q_proj.loranew_A.default.weight"]
    gate_basis = strategy.rep_mats["block.mlp.gate_proj.weight"]
    expected_a = project_rows(handle.a.grad[1:].clone(), a_basis)
    expected_gate = project_rows(
        model.block.mlp.gate_proj.weight.grad.clone(), gate_basis
    )
    expected_b = handle.b.grad.clone()

    strategy.project_gradients(context)

    assert handle.base_weight.grad is None
    torch.testing.assert_close(handle.a.grad[1:], expected_a)
    torch.testing.assert_close(handle.b.grad, expected_b)
    torch.testing.assert_close(model.block.mlp.gate_proj.weight.grad, expected_gate)
