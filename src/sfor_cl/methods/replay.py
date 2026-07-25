import random
from dataclasses import dataclass, field
from typing import Any

from sfor_cl.methods.base import NoOpStrategy


@dataclass(slots=True)
class ReplayMemory:
    capacity: int
    seed: int
    rows: list[dict[str, Any]] = field(default_factory=list)
    seen: int = 0
    _random: random.Random = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.capacity <= 0:
            raise ValueError("replay capacity must be positive")
        self._random = random.Random(self.seed)

    def add(self, row: dict[str, Any]) -> None:
        self.seen += 1
        if len(self.rows) < self.capacity:
            self.rows.append(dict(row))
            return
        replacement = self._random.randrange(self.seen)
        if replacement < self.capacity:
            self.rows[replacement] = dict(row)


class ReplayStrategy(NoOpStrategy):
    adaptation = "lora"
    execution_mode = "sequential_replay"

    def __init__(self, capacity: int = 500, seed: int = 42) -> None:
        self.memory = ReplayMemory(capacity, seed)

    def after_task(self, context: Any) -> None:
        candidates = context.method_data.get("replay_candidates")
        if candidates is None:
            raise RuntimeError("Replay requires a replay_candidates callback")
        for row in candidates(context.task_name):
            self.memory.add(row)

    def state_dict(self) -> dict[str, Any]:
        return {
            "capacity": self.memory.capacity,
            "seed": self.memory.seed,
            "rows": self.memory.rows,
            "seen": self.memory.seen,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        memory = ReplayMemory(int(state["capacity"]), int(state["seed"]))
        memory.rows = [dict(row) for row in state["rows"]]
        memory.seen = int(state["seen"])
        self.memory = memory
