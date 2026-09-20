import random
from collections.abc import Sequence
from typing import Any


class FixedBudgetReplayDataset:
    def __init__(
        self,
        current: Sequence[Any],
        memory: Sequence[Any],
        fraction: float,
        seed: int,
        task_index: int,
    ) -> None:
        if not 0.0 <= fraction <= 1.0:
            raise ValueError("replay fraction must be in [0, 1]")
        self.current = current
        self.memory = memory
        self.replacement_count = round(len(current) * fraction) if memory else 0
        rng = random.Random(seed + task_index)
        self.replacement_indices = tuple(
            sorted(rng.sample(range(len(current)), self.replacement_count))
        )
        self._replacements = {
            index: rng.randrange(len(memory)) for index in self.replacement_indices
        }

    def __len__(self) -> int:
        return len(self.current)

    def __getitem__(self, index: int) -> Any:
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        memory_index = self._replacements.get(index)
        if memory_index is None:
            return self.current[index]
        record = self.memory[memory_index]
        tokenized = getattr(record, "tokenized", record)
        return dict(tokenized) if isinstance(tokenized, dict) else tokenized
