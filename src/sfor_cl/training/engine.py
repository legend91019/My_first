import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class EngineContext:
    task_index: int = 0
    task_name: str = ""
    epoch: int = 0
    batch_index: int = 0
    task_optimizer_step: int = 0
    sequence_optimizer_step: int = 0
    planned_task_steps: int = 0
    model: Any = None
    optimizer: Any = None
    scheduler: Any = None
    method_data: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class TaskRuntime:
    optimizer: Any
    scheduler: Any
    planned_steps: int


@dataclass(frozen=True, slots=True)
class EngineCallbacks:
    batches: Callable[[str, int], Iterable[Any]]
    planned_steps: Callable[[str], int]
    build_task_runtime: Callable[[EngineContext, int], TaskRuntime]
    loss: Callable[[str, Any], Any]
    save_stage: Callable[[EngineContext], None]
    evaluate_stage: Callable[[EngineContext], None]
    probe_step: Callable[[EngineContext], None] | None = None
    task_started: Callable[[EngineContext], None] | None = None
    after_backward: Callable[[EngineContext], None] | None = None


class ContinualEngine:
    def __init__(
        self,
        *,
        tasks: Sequence[str],
        strategy: Any,
        callbacks: EngineCallbacks,
        accumulation: int,
        epochs: int,
        model: Any = None,
    ) -> None:
        if accumulation <= 0 or epochs <= 0:
            raise ValueError("accumulation and epochs must be positive")
        self.tasks = tuple(tasks)
        self.strategy = strategy
        self.callbacks = callbacks
        self.accumulation = accumulation
        self.epochs = epochs
        self.context = EngineContext(model=model)

    def run(self, start_task_index: int = 0) -> EngineContext:
        if not 0 <= start_task_index <= len(self.tasks):
            raise ValueError("start_task_index is outside the task sequence")
        self.strategy.on_sequence_start(self.context)
        for task_index in range(start_task_index, len(self.tasks)):
            task_name = self.tasks[task_index]
            self.context.task_index = task_index
            self.context.task_name = task_name
            self.context.method_data["task_started_at"] = time.perf_counter()
            self.context.method_data["task_auxiliary_start"] = (
                self.context.method_data.get("auxiliary_forwards", 0)
            )
            self.context.method_data.pop("history_check_passed", None)
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
            except ImportError:
                pass
            self.strategy.before_task(self.context)
            planned_steps = self.callbacks.planned_steps(task_name)
            runtime = self.callbacks.build_task_runtime(self.context, planned_steps)
            self.context.optimizer = runtime.optimizer
            self.context.scheduler = runtime.scheduler
            self.context.planned_task_steps = runtime.planned_steps
            self.context.task_optimizer_step = 0
            runtime.optimizer.zero_grad()
            if self.callbacks.task_started is not None:
                self.callbacks.task_started(self.context)
            for epoch in range(self.epochs):
                self.context.epoch = epoch
                batches = tuple(self.callbacks.batches(task_name, epoch))
                for start in range(0, len(batches), self.accumulation):
                    group = batches[start : start + self.accumulation]
                    for offset, batch in enumerate(group):
                        self.context.batch_index = start + offset
                        loss = self.callbacks.loss(task_name, batch)
                        loss = self.strategy.augment_loss(loss, self.context)
                        self.strategy.backward(loss, self.context, len(group))
                        if self.callbacks.after_backward is not None:
                            self.callbacks.after_backward(self.context)
                    self.strategy.project_gradients(self.context)
                    self.strategy.before_optimizer_step(self.context)
                    runtime.optimizer.step()
                    self.context.task_optimizer_step += 1
                    self.context.sequence_optimizer_step += 1
                    self.strategy.after_optimizer_step(self.context)
                    runtime.scheduler.step()
                    if self.callbacks.probe_step is not None:
                        self.callbacks.probe_step(self.context)
                    runtime.optimizer.zero_grad()
            if self.context.task_optimizer_step != runtime.planned_steps:
                raise RuntimeError(
                    f"executed {self.context.task_optimizer_step} task steps, expected "
                    f"{runtime.planned_steps} for task {task_name}"
                )
            self.strategy.after_task(self.context)
            self.context.method_data["history_check_passed"] = True
            self.context.method_data["task_training_finished_at"] = time.perf_counter()
            self.callbacks.evaluate_stage(self.context)
            self.callbacks.save_stage(self.context)
        return self.context
