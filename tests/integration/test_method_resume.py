import random
import tempfile
from dataclasses import fields, is_dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn

from sfor_cl.methods.bsr import BsrStrategy
from sfor_cl.methods.cl_lora import ClLoraStrategy
from sfor_cl.methods.ewc import EwcState, EwcStrategy
from sfor_cl.methods.gorp import GorpStrategy
from sfor_cl.methods.inflora import InfLoraStrategy
from sfor_cl.methods.replay import ReplayStrategy
from sfor_cl.methods.sd_lora import SdLoraStrategy
from sfor_cl.models.adapters import iter_peft_lora_handles
from sfor_cl.runtime.manifest import RunStore, stable_run_id
from sfor_cl.subspaces.features import HistoricalFeatureCollector
from sfor_cl.training import runner as training_runner
from sfor_cl.training.checkpoint import (
    build_stage_checkpoint,
    load_latest_stage,
    load_stage,
    save_torch_checkpoint,
)
from sfor_cl.training.engine import ContinualEngine, EngineCallbacks, TaskRuntime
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


class _Attention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = TinyPeftLayer(rank=1)
        self.v_proj = TinyPeftLayer(rank=1)


class _Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = _Attention()


class _TinyClModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_Block(), _Block()])

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        result = values
        for block in self.model.layers:
            result = block.self_attn.q_proj(result) + block.self_attn.v_proj(result)
        return result


class _NoOpScheduler:
    def step(self) -> None:
        return None

    def state_dict(self) -> dict[str, Any]:
        return {}


def _assert_equal(expected: Any, actual: Any) -> None:
    if isinstance(expected, torch.Tensor):
        assert isinstance(actual, torch.Tensor)
        assert torch.equal(expected, actual)
    elif isinstance(expected, np.ndarray):
        assert isinstance(actual, np.ndarray)
        np.testing.assert_array_equal(expected, actual)
    elif is_dataclass(expected):
        assert type(expected) is type(actual)
        for field in fields(expected):
            _assert_equal(getattr(expected, field.name), getattr(actual, field.name))
    elif isinstance(expected, dict):
        assert expected.keys() == actual.keys()
        for key, value in expected.items():
            _assert_equal(value, actual[key])
    elif isinstance(expected, (list, tuple)):
        assert len(expected) == len(actual)
        for left, right in zip(expected, actual, strict=True):
            _assert_equal(left, right)
    else:
        assert expected == actual


def _adapter_tensors(model: nn.Module) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    return {
        handle.name: (handle.a.detach().cpu().clone(), handle.b.detach().cpu().clone())
        for handle in iter_peft_lora_handles(model)
    }


def _write_stage(
    store: RunStore,
    model: nn.Module,
    strategy: Any,
    *,
    sequence_optimizer_step: int = 1,
) -> None:
    score_matrix = np.array([[0.75, np.nan], [np.nan, np.nan]])
    protocol = {"method": type(strategy).__name__, "tasks": [{"task_index": 0}]}
    checkpoint = build_stage_checkpoint(
        model,
        strategy,
        sequence_optimizer_step=sequence_optimizer_step,
        score_matrix=score_matrix,
        protocol_audit=protocol,
    )
    store.write_stage(
        0,
        "task_a",
        {"optimizer_step": sequence_optimizer_step},
        artifacts=lambda stage: save_torch_checkpoint(
            stage / "training_state.pt", checkpoint
        ),
    )


def test_stage_checkpoint_retains_closed_task_runtime_for_audit() -> None:
    model = _TinyModel()
    strategy = ReplayStrategy(capacity=3, seed=17)
    optimizer_state = {"state": {0: {"step": 1}}, "param_groups": [{"lr": 0.01}]}
    scheduler_state = {"last_epoch": 1, "_last_lr": [0.0]}

    checkpoint = build_stage_checkpoint(
        model,
        strategy,
        sequence_optimizer_step=1,
        score_matrix=np.array([[0.75]]),
        protocol_audit={"method": "replay_5pct", "tasks": []},
        optimizer_state=optimizer_state,
        scheduler_state=scheduler_state,
    )

    assert checkpoint["optimizer"] == optimizer_state
    assert checkpoint["scheduler"] == scheduler_state


def test_explicit_stage_restore_does_not_select_the_latest_checkpoint() -> None:
    model = _TinyModel()
    strategy = ReplayStrategy(capacity=3, seed=17)
    config = {"experiment": "explicit-stage", "seed": 17}
    with tempfile.TemporaryDirectory() as directory:
        store = RunStore(Path(directory), stable_run_id(config), config)
        store.initialize()
        with torch.no_grad():
            next(iter(iter_peft_lora_handles(model))).a.fill_(0.25)
        _write_stage(store, model, strategy, sequence_optimizer_step=1)
        with torch.no_grad():
            next(iter(iter_peft_lora_handles(model))).a.fill_(0.75)
        checkpoint = build_stage_checkpoint(
            model,
            strategy,
            sequence_optimizer_step=2,
            score_matrix=np.array([[0.75, np.nan], [0.5, 0.8]]),
            protocol_audit={"method": "ReplayStrategy", "tasks": []},
        )
        store.write_stage(
            1,
            "task_b",
            {"optimizer_step": 2},
            artifacts=lambda stage: save_torch_checkpoint(
                stage / "training_state.pt", checkpoint
            ),
        )

        restored = _TinyModel()
        state = load_stage(
            restored, ReplayStrategy(capacity=3, seed=17), store.completed_stages()[0]
        )

    restored_a = next(iter(iter_peft_lora_handles(restored))).a
    torch.testing.assert_close(restored_a, torch.full_like(restored_a, 0.25))
    assert state.next_task_index == 1
    assert state.sequence_optimizer_step == 1


def test_runner_restores_historical_feature_collector_from_runtime_state() -> None:
    source = HistoricalFeatureCollector(sample_budget_per_layer=8)
    source.set_attention_mask(torch.ones(1, 1, dtype=torch.long))
    source.capture("block.q_proj", torch.tensor([[[1.0, 2.0]]]))
    runtime_state = {"feature_collector": source.state_dict()}

    assert hasattr(training_runner, "restore_feature_collector")
    restored = training_runner.restore_feature_collector("sfor", runtime_state)

    assert restored is not None
    torch.testing.assert_close(
        torch.cat(restored.samples["block.q_proj"]),
        torch.tensor([[1.0, 2.0]]),
    )
    assert "feature_collector" not in runtime_state


def _context(model: nn.Module, task_index: int = 0) -> SimpleNamespace:
    return SimpleNamespace(
        task_index=task_index,
        task_name=f"task_{task_index}",
        model=model,
        method_data={},
    )


def _prepare_ewc() -> tuple[nn.Module, Any]:
    model = _TinyModel()
    strategy = EwcStrategy(weight=3.0)
    strategy.states = [
        EwcState(
            means={"block.q_proj.lora_A.default.weight": np.ones((1, 2), np.float32)},
            fisher={
                "block.q_proj.lora_A.default.weight": np.full((1, 2), 2.0, np.float32)
            },
            sample_count=2,
        )
    ]
    return model, strategy


def _prepare_inflora() -> tuple[nn.Module, Any]:
    model = _TinyModel()
    strategy = InfLoraStrategy(rank=1)
    context = _context(model)
    features = {"block.q_proj": np.eye(2, dtype=np.float32)}
    context.method_data = {
        "task_feature_collector": lambda task, phase: features,
        "total_tasks": 2,
    }
    strategy.before_task(context)
    strategy.after_task(context)
    return model, strategy


def _prepare_cl_lora() -> tuple[nn.Module, Any]:
    model = _TinyClModel()
    strategy = ClLoraStrategy(rank=1, seed=13)
    strategy.before_task(_context(model))
    assert strategy.component_bank is not None
    with torch.no_grad():
        strategy.component_bank.current.fill_(0.63)
    return model, strategy


def _prepare_gorp() -> tuple[nn.Module, Any]:
    model = _TinyGorpModel()
    strategy = GorpStrategy(energy=0.9, rank=1)
    context = _context(model)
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
    return model, strategy


def _prepare_sd_lora_bsr() -> tuple[nn.Module, Any]:
    model = _TinyModel()
    strategy = BsrStrategy(SdLoraStrategy(base_rank=1), "task_block")
    context = _context(model)
    strategy.before_task(context)
    controller = strategy.host.controllers["block.q_proj"]
    with torch.no_grad():
        controller.current_gate.fill_(0.71)
    strategy.last_wrp_violations["block.q_proj"] = (0.2, 0.0)
    strategy.after_task(context)
    return model, strategy


@pytest.mark.parametrize(
    ("prepare", "restored_model"),
    [
        (_prepare_ewc, _TinyModel),
        (_prepare_inflora, _TinyModel),
        (_prepare_cl_lora, _TinyClModel),
        (_prepare_gorp, _TinyGorpModel),
        (_prepare_sd_lora_bsr, _TinyModel),
    ],
    ids=("ewc", "inflora", "cl_lora", "gorp", "sd_lora_bsr"),
)
def test_method_state_restores_after_reconstructing_a_tiny_model(
    prepare: Any, restored_model: Any
) -> None:
    random.seed(17)
    np.random.seed(17)
    torch.manual_seed(17)
    model, strategy = prepare()
    expected_adapters = _adapter_tensors(model)
    expected_state = strategy.state_dict()
    config = {"experiment": "resume-method", "seed": 17}
    with tempfile.TemporaryDirectory() as directory:
        store = RunStore(Path(directory), stable_run_id(config), config)
        store.initialize()
        _write_stage(store, model, strategy)
        expected_rng = (random.random(), float(np.random.random()), torch.rand(1))

        restored = restored_model()
        restored_strategy = (
            BsrStrategy(SdLoraStrategy(base_rank=1), "task_block")
            if isinstance(strategy, BsrStrategy)
            else type(strategy)()
        )
        state = load_latest_stage(restored, restored_strategy, store)

    assert state.next_task_index == 1
    assert state.sequence_optimizer_step == 1
    np.testing.assert_equal(
        state.score_matrix, np.array([[0.75, np.nan], [np.nan, np.nan]])
    )
    assert state.protocol_audit == {
        "method": type(strategy).__name__,
        "tasks": [{"task_index": 0}],
    }
    _assert_equal(expected_adapters, _adapter_tensors(restored))
    _assert_equal(expected_state, restored_strategy.state_dict())
    actual_rng = (random.random(), float(np.random.random()), torch.rand(1))
    _assert_equal(expected_rng, actual_rng)
    if isinstance(strategy, GorpStrategy):
        original = next(iter(iter_peft_lora_handles(model))).base_weight
        recovered = next(iter(iter_peft_lora_handles(restored))).base_weight
        assert torch.equal(original, recovered)
    if isinstance(strategy, ClLoraStrategy):
        assert restored_strategy.component_bank is not None
        assert restored_strategy.controllers
        _assert_equal(
            expected_state["components"],
            restored_strategy.state_dict()["components"],
        )


def _run_replay_sequence(
    model: nn.Module,
    strategy: ReplayStrategy,
    tasks: tuple[str, ...],
    *,
    store: RunStore | None = None,
    start_task_index: int = 0,
    sequence_optimizer_step: int = 0,
    score_matrix: np.ndarray | None = None,
    protocol: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[int]]:
    score_matrix = (
        np.full((2, 2), np.nan) if score_matrix is None else score_matrix.copy()
    )
    protocol = (
        {"method": "replay", "tasks": []}
        if protocol is None
        else {"method": protocol["method"], "tasks": list(protocol["tasks"])}
    )
    runtime_ids: list[int] = []

    def build_runtime(context: Any, planned_steps: int) -> TaskRuntime:
        optimizer = torch.optim.SGD(
            (parameter for parameter in model.parameters() if parameter.requires_grad),
            lr=0.05,
        )
        runtime_ids.append(id(optimizer))
        return TaskRuntime(optimizer, _NoOpScheduler(), planned_steps)

    def save_stage(context: Any) -> None:
        protocol["tasks"].append({"task_index": context.task_index})
        score_matrix[context.task_index, context.task_index] = float(context.task_index)
        if store is None:
            return
        checkpoint = build_stage_checkpoint(
            model,
            strategy,
            sequence_optimizer_step=context.sequence_optimizer_step,
            score_matrix=score_matrix,
            protocol_audit=protocol,
        )
        store.write_stage(
            context.task_index,
            context.task_name,
            {"optimizer_step": context.sequence_optimizer_step},
            artifacts=lambda stage: save_torch_checkpoint(
                stage / "training_state.pt", checkpoint
            ),
        )

    callbacks = EngineCallbacks(
        batches=lambda task, epoch: (torch.tensor([[1.0, 2.0]]),),
        planned_steps=lambda task: 1,
        build_task_runtime=build_runtime,
        loss=lambda task, values: model(values).sum() * torch.rand(()),
        save_stage=save_stage,
        evaluate_stage=lambda context: None,
    )
    engine = ContinualEngine(
        tasks=tasks,
        strategy=strategy,
        callbacks=callbacks,
        accumulation=1,
        epochs=1,
        model=model,
    )
    engine.context.method_data["replay_candidates"] = lambda task: (
        {"id": task, "draw": random.random()} for _ in range(3)
    )
    engine.context.sequence_optimizer_step = sequence_optimizer_step
    engine.run(start_task_index=start_task_index)
    return {"score_matrix": score_matrix, "protocol": protocol}, runtime_ids


def test_interrupted_reconstructed_sequence_matches_an_uninterrupted_run() -> None:
    random.seed(31)
    np.random.seed(31)
    torch.manual_seed(31)
    initial = _TinyModel().state_dict()
    training_rng = torch.get_rng_state()
    full_model = _TinyModel()
    full_model.load_state_dict(initial)
    torch.set_rng_state(training_rng)
    full_strategy = ReplayStrategy(capacity=3, seed=31)
    full_state, full_runtimes = _run_replay_sequence(
        full_model, full_strategy, ("task_a", "task_b")
    )

    random.seed(31)
    np.random.seed(31)
    torch.manual_seed(31)
    interrupted_model = _TinyModel()
    interrupted_model.load_state_dict(initial)
    torch.set_rng_state(training_rng)
    config = {"experiment": "resume-sequence", "seed": 31}
    with tempfile.TemporaryDirectory() as directory:
        store = RunStore(Path(directory), stable_run_id(config), config)
        store.initialize()
        _run_replay_sequence(
            interrupted_model,
            ReplayStrategy(capacity=3, seed=31),
            ("task_a",),
            store=store,
        )
        resumed_model = _TinyModel()
        resumed_strategy = ReplayStrategy(capacity=3, seed=31)
        resume = load_latest_stage(resumed_model, resumed_strategy, store)
        resumed_state, resumed_runtimes = _run_replay_sequence(
            resumed_model,
            resumed_strategy,
            ("task_a", "task_b"),
            start_task_index=resume.next_task_index,
            sequence_optimizer_step=resume.sequence_optimizer_step,
            score_matrix=resume.score_matrix,
            protocol=resume.protocol_audit,
        )

    _assert_equal(_adapter_tensors(full_model), _adapter_tensors(resumed_model))
    _assert_equal(full_strategy.state_dict(), resumed_strategy.state_dict())
    _assert_equal(full_state, resumed_state)
    assert len(set(full_runtimes)) == 2
    assert len(set(resumed_runtimes)) == 1
