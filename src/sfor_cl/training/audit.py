import math
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class TaskAudit:
    task_name: str
    task_index: int
    planned_steps: int
    executed_steps: int
    configured_lr: float
    initial_lr: float
    final_lr: float
    wall_time_seconds: float
    peak_allocated_bytes: int
    peak_reserved_bytes: int
    trainable_parameters: int
    stored_parameters: int
    training_examples: int
    replay_replacements: int = 0
    fisher_examples: int = 0
    auxiliary_forwards: int = 0
    svd_count: int = 0
    method_resources: dict[str, Any] = field(default_factory=dict)
    loss_components: dict[str, float] = field(default_factory=dict)
    history_unchanged: bool = True
    wrp_post_violation: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ProtocolAudit:
    def __init__(self, method: str) -> None:
        self.method = method
        self.tasks: list[TaskAudit] = []

    def finish_task(self, task: TaskAudit) -> None:
        if task.executed_steps != task.planned_steps:
            raise ValueError("optimizer steps do not match the plan")
        if not math.isclose(task.initial_lr, task.configured_lr, rel_tol=1e-9):
            raise ValueError("initial learning rate differs from configuration")
        if task.wall_time_seconds <= 0 or not math.isfinite(task.wall_time_seconds):
            raise ValueError("wall time must be finite and positive")
        if task.peak_allocated_bytes < 0 or task.peak_reserved_bytes < 0:
            raise ValueError("GPU memory measurements cannot be negative")
        counts = (
            task.trainable_parameters,
            task.stored_parameters,
            task.training_examples,
            task.auxiliary_forwards,
            task.svd_count,
        )
        if any(value < 0 for value in counts):
            raise ValueError("protocol resource counts cannot be negative")
        if any(
            not math.isfinite(value) or value < 0
            for value in _numeric_values(task.method_resources)
        ):
            raise ValueError(
                "method resource measurements must be finite and non-negative"
            )
        if not all(
            math.isfinite(value)
            for value in (
                task.final_lr,
                task.wrp_post_violation,
                *task.loss_components.values(),
            )
        ):
            raise ValueError("protocol loss or invariant value is non-finite")
        if not task.history_unchanged:
            raise ValueError("historical parameters changed")
        if task.wrp_post_violation > 1e-5:
            raise ValueError("WRP post violation exceeds tolerance")
        expected_replay = (
            0 if task.task_index == 0 else round(task.training_examples * 0.05)
        )
        if self.method == "replay_5pct" and task.replay_replacements != expected_replay:
            raise ValueError("Replay-5% replacement budget mismatch")
        if self.method == "ewc" and task.fisher_examples != 100:
            raise ValueError("Fisher example budget mismatch")
        self.tasks.append(task)

    def to_dict(self) -> dict[str, Any]:
        return {"method": self.method, "tasks": [task.to_dict() for task in self.tasks]}


def _numeric_values(value: Any) -> list[float]:
    if isinstance(value, bool):
        return []
    if isinstance(value, (int, float)):
        return [float(value)]
    if isinstance(value, dict):
        return [item for nested in value.values() for item in _numeric_values(nested)]
    if isinstance(value, (list, tuple)):
        return [item for nested in value for item in _numeric_values(nested)]
    return []
