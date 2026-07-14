import math
from typing import Any


def optimizer_step_count(num_batches: int, epochs: int, accumulation: int) -> int:
    if num_batches < 0 or epochs <= 0 or accumulation <= 0:
        raise ValueError(
            "batches must be non-negative; epochs and accumulation positive"
        )
    return math.ceil(num_batches / accumulation) * epochs


def build_linear_scheduler(
    optimizer: object, total_steps: int, warmup_steps: int = 0
) -> Any:
    if total_steps <= 0 or not 0 <= warmup_steps < total_steps:
        raise ValueError("scheduler step counts are invalid")
    try:
        from transformers import get_linear_schedule_with_warmup
    except ImportError as exc:
        raise RuntimeError("Transformers is required to build the scheduler") from exc
    return get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)


class ConstantScheduler:
    def step(self) -> None:
        pass

    def state_dict(self) -> dict[str, str]:
        return {"type": "constant"}
