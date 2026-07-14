from collections.abc import Iterable
from typing import Any

from sfor_cl.config.schema import TrainerConfig


def build_adamw(parameters: Iterable[Any], config: TrainerConfig) -> Any:
    try:
        from torch.optim import AdamW
    except ImportError as exc:
        raise RuntimeError("PyTorch is required to build AdamW") from exc
    return AdamW(
        parameters,
        lr=config.learning_rate,
        betas=(config.beta1, config.beta2),
        eps=config.epsilon,
        weight_decay=config.weight_decay,
    )
