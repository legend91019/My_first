from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class EngineContext:
    task_index: int = 0
    task_name: str = ""
    epoch: int = 0
    batch_index: int = 0
    optimizer_step: int = 0
    model: Any = None
    optimizer: Any = None
    method_data: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class EngineCallbacks:
    batches: Callable[[str], Iterable[Any]]
    loss: Callable[[str, Any], Any]
    save_stage: Callable[[EngineContext], None]
    evaluate_stage: Callable[[EngineContext], None]
    probe_step: Callable[[EngineContext], None] | None = None


class ContinualEngine:
    def __init__(
        self,
        *,
        tasks: Sequence[str],
        strategy: Any,
        optimizer: Any,
        scheduler: Any,
        callbacks: EngineCallbacks,
        accumulation: int,
        epochs: int,
        model: Any = None,
    ) -> None:
        if accumulation <= 0 or epochs <= 0:
            raise ValueError("accumulation and epochs must be positive")
        self.tasks = tuple(tasks)
        self.strategy = strategy
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.callbacks = callbacks
        self.accumulation = accumulation
        self.epochs = epochs
        self.context = EngineContext(model=model, optimizer=optimizer)

    def run(self) -> EngineContext:
        self.strategy.on_sequence_start(self.context)
        for task_index, task_name in enumerate(self.tasks):
            self.context.task_index = task_index
            self.context.task_name = task_name
            self.strategy.before_task(self.context)
            self.optimizer.zero_grad()
            for epoch in range(self.epochs):
                self.context.epoch = epoch
                batches = tuple(self.callbacks.batches(task_name))
                for start in range(0, len(batches), self.accumulation):
                    group = batches[start : start + self.accumulation]
                    for offset, batch in enumerate(group):
                        self.context.batch_index = start + offset
                        loss = self.callbacks.loss(task_name, batch)
                        loss = self.strategy.augment_loss(loss, self.context)
                        (loss / len(group)).backward()
                    self.strategy.project_gradients(self.context)
                    self.strategy.before_optimizer_step(self.context)
                    self.optimizer.step()
                    self.strategy.after_optimizer_step(self.context)
                    self.scheduler.step()
                    self.context.optimizer_step += 1
                    if self.callbacks.probe_step is not None:
                        self.callbacks.probe_step(self.context)
                    self.optimizer.zero_grad()
            self.strategy.after_task(self.context)
            self.callbacks.save_stage(self.context)
            self.callbacks.evaluate_stage(self.context)
        return self.context
