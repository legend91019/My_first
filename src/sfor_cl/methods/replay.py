import random
from dataclasses import dataclass, field
from typing import Any

from sfor_cl.methods.base import NoOpStrategy


@dataclass(slots=True)
class ReplayRecord:
    task_name: str
    tokenized: dict[str, Any]


@dataclass(slots=True)
class ReplayMemory:
    capacity: int
    seed: int
    rows: list[ReplayRecord] = field(default_factory=list)
    seen: int = 0
    _random: random.Random = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.capacity <= 0:
            raise ValueError("replay capacity must be positive")
        self._random = random.Random(self.seed)

    def add(self, task_name: str, tokenized: dict[str, Any]) -> None:
        record = ReplayRecord(task_name, dict(tokenized))
        self.seen += 1
        if len(self.rows) < self.capacity:
            self.rows.append(record)
            return
        replacement = self._random.randrange(self.seen)
        if replacement < self.capacity:
            self.rows[replacement] = record

    def state_dict(self) -> dict[str, Any]:
        return {
            "capacity": self.capacity,
            "seed": self.seed,
            "rows": [
                {"task_name": row.task_name, "tokenized": row.tokenized}
                for row in self.rows
            ],
            "seen": self.seen,
            "rng_state": self._random.getstate(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.capacity = int(state["capacity"])
        self.seed = int(state["seed"])
        self.rows = [
            ReplayRecord(str(row["task_name"]), dict(row["tokenized"]))
            for row in state["rows"]
        ]
        self.seen = int(state["seen"])
        self._random = random.Random(self.seed)
        self._random.setstate(state["rng_state"])


class ReplayStrategy(NoOpStrategy):
    adaptation = "lora"
    execution_mode = "sequential_replay"

    def __init__(
        self, capacity: int = 500, fraction: float = 0.05, seed: int = 42
    ) -> None:
        self.memory = ReplayMemory(capacity, seed)
        self.fraction = fraction

    def after_task(self, context: Any) -> None:
        candidates = context.method_data.get("replay_candidates")
        if candidates is None:
            raise RuntimeError("Replay requires a replay_candidates callback")
        for row in candidates(context.task_name):
            self.memory.add(context.task_name, row)

    def state_dict(self) -> dict[str, Any]:
        return {"fraction": self.fraction, "memory": self.memory.state_dict()}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        memory_state = state.get("memory", state)
        memory = ReplayMemory(
            int(memory_state["capacity"]), int(memory_state["seed"])
        )
        memory.load_state_dict(memory_state)
        self.memory = memory
        self.fraction = float(state.get("fraction", 0.05))
