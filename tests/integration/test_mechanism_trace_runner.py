from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch import nn

from sfor_cl.probes.dataset import ProbeAssetManifest
from sfor_cl.subspaces.features import HistoricalFeatureCollector
from sfor_cl.training.engine import ContinualEngine, EngineCallbacks, TaskRuntime
from sfor_cl.training.mechanism_trace import MechanismTraceController
from tests.unit.test_sd_lora import TinyPeftLayer


class _TinyCausalLora(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embedding = nn.Embedding(10, 2)
        self.block = nn.Module()
        self.block.q_proj = TinyPeftLayer(rank=1)
        self.lm_head = nn.Linear(2, 8, bias=False)

    def get_input_embeddings(self):
        return self.embedding

    def forward(self, input_ids, attention_mask):
        del attention_mask
        hidden = self.block.q_proj(self.embedding(input_ids))
        return SimpleNamespace(logits=self.lm_head(hidden))


class _NoOpStrategy:
    def __init__(self, collector=None, model=None) -> None:
        self.collector = collector
        self.model = model

    def on_sequence_start(self, context):
        return None

    def before_task(self, context):
        if context.task_index == 1 and self.collector is not None:
            from sfor_cl.models.adapters import iter_peft_lora_handles

            self.collector.attach(list(iter_peft_lora_handles(self.model)))
        return None

    def build_optimizer(self, parameters, trainer):
        del trainer
        return torch.optim.SGD(parameters, lr=0.01)

    def augment_loss(self, loss, context):
        return loss

    def backward(self, loss, context, divisor):
        (loss / divisor).backward()

    def project_gradients(self, context):
        return None

    def before_optimizer_step(self, context):
        return None

    def after_optimizer_step(self, context):
        return None

    def after_task(self, context):
        return None


class _Scheduler:
    def step(self):
        return None


def _probe_batch() -> dict[str, torch.Tensor]:
    return {
        "input_ids": torch.tensor([[1, 2, 3], [1, 4, 5]]),
        "attention_mask": torch.ones(2, 3, dtype=torch.long),
        "labels": torch.tensor([[-100, 2, 3], [-100, 4, 5]]),
    }


def _manifest() -> ProbeAssetManifest:
    return ProbeAssetManifest.build(
        task="dbpedia",
        split="test",
        rows=[
            {"sentence": "first", "label": "A"},
            {"sentence": "second", "label": "B"},
        ],
        source_indices=(3, 9),
        labels=("A", "B"),
        serialized_prompts=("prompt-a", "prompt-b"),
        seed=1729,
        asset_hash="asset-hash",
    )


def test_two_task_trace_records_start_intervals_final_and_resumable_anchor(
    tmp_path,
) -> None:
    model = _TinyCausalLora()
    controller = MechanismTraceController(
        model=model,
        method="projected_lora_wrp",
        seed=42,
        trace_task_index=1,
        interval=2,
        probe_batches=[_probe_batch()],
        option_token_paths=((2, 3), (4, 5)),
        device=torch.device("cpu"),
        probe_manifest=_manifest(),
    )
    planned = {"task_1": 1, "task_2": 5}

    def runtime(context, steps):
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        return TaskRuntime(optimizer, _Scheduler(), steps)

    def loss(task, batch):
        del task, batch
        return sum(parameter.square().sum() for parameter in model.parameters())

    def evaluate(context):
        if context.task_index == 0:
            controller.capture_task1_anchor(
                old_bases={"block.q_proj": torch.tensor([[1.0], [0.0]])}
            )

    def save(context):
        if context.task_index == 0:
            controller.save_anchor(tmp_path / "mechanism_anchor.safetensors")

    callbacks = EngineCallbacks(
        batches=lambda task, epoch: tuple(range(planned[task])),
        planned_steps=lambda task: planned[task],
        build_task_runtime=runtime,
        loss=loss,
        save_stage=save,
        evaluate_stage=evaluate,
        task_started=controller.on_task_started,
        probe_step=controller.on_optimizer_step,
    )
    engine = ContinualEngine(
        tasks=("task_1", "task_2"),
        strategy=_NoOpStrategy(),
        callbacks=callbacks,
        accumulation=1,
        epochs=1,
        model=model,
    )

    context = engine.run()
    controller.write(tmp_path / "probes")

    steps = pd.read_parquet(tmp_path / "probes" / "task2_steps.parquet")
    layers = pd.read_parquet(tmp_path / "probes" / "layers.parquet")
    assert steps["local_step"].tolist() == [0, 2, 4, 5]
    assert layers["local_step"].tolist() == [0, 2, 4, 5]
    assert context.sequence_optimizer_step == 6
    assert context.task_optimizer_step == 5
    assert np.isfinite(steps.select_dtypes(include="number").to_numpy()).all()
    assert set(steps["probe_manifest_hash"]) == {_manifest().manifest_hash}
    assert (tmp_path / "probes" / "probe_manifest.json").is_file()
    assert (tmp_path / "mechanism_anchor.safetensors").is_file()

    restored = MechanismTraceController(
        model=model,
        method="projected_lora_wrp",
        seed=42,
        trace_task_index=1,
        interval=2,
        probe_batches=[_probe_batch()],
        option_token_paths=((2, 3), (4, 5)),
        device=torch.device("cpu"),
        probe_manifest=_manifest(),
    )
    restored.load_anchor(tmp_path / "mechanism_anchor.safetensors")
    assert restored.anchor_hash == controller.anchor_hash


def test_free_generation_trace_probe_does_not_require_feature_collector_mask() -> None:
    model = _TinyCausalLora()
    collector = HistoricalFeatureCollector(sample_budget_per_layer=8)
    controller = MechanismTraceController(
        model=model,
        method="projected_lora_wrp",
        seed=42,
        trace_task_index=1,
        interval=2,
        probe_batches=[_probe_batch()],
        option_token_paths=((2, 3), (4, 5)),
        device=torch.device("cpu"),
        probe_manifest=_manifest(),
        free_generation_evaluator=lambda: float(
            0.5
        ),
        feature_collector=collector,
    )
    controller.capture_task1_anchor(
        old_bases={"block.q_proj": torch.tensor([[1.0], [0.0]])}
    )
    from sfor_cl.models.adapters import iter_peft_lora_handles

    collector.attach(list(iter_peft_lora_handles(model)))
    controller.on_task_started(
        type(
            "Context",
            (),
            {
                "task_index": 1,
                "task_optimizer_step": 0,
                "sequence_optimizer_step": 1,
                "task_name": "task_2",
                "planned_task_steps": 5,
            },
        )()
    )
    assert collector._capture_enabled is True
    assert collector._hooks == []
