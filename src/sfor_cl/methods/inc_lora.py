from typing import Any

from sfor_cl.methods.olora import OLoraStrategy


class IncLoraStrategy(OLoraStrategy):
    """Allocate a new LoRA rank block per task without orthogonality loss."""

    def __init__(self, base_rank: int = 8) -> None:
        super().__init__(weight=0.0, base_rank=base_rank)

    def augment_loss(self, loss: Any, context: Any) -> Any:
        del context
        return loss
