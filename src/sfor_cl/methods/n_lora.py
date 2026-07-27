"""N-LoRA with a sparsity penalty on the current task's effective ``B @ A``."""

from typing import Any

from sfor_cl.methods.olora import OLoraStrategy
from sfor_cl.models.adapters import iter_peft_lora_handles
from sfor_cl.models.task_blocks import effective_update


class NLoraStrategy(OLoraStrategy):
    def __init__(self, l1_weight: float = 1e-5, base_rank: int = 8) -> None:
        if l1_weight < 0:
            raise ValueError("N-LoRA L1 weight must be non-negative")
        super().__init__(weight=0.0, base_rank=base_rank)
        self.l1_weight = l1_weight

    def augment_loss(self, loss: Any, context: Any) -> Any:
        if context.model is None:
            return loss
        penalty = loss.new_zeros(())
        for handle in iter_peft_lora_handles(context.model):
            span = self.block_manager.current(handle.name)
            penalty = penalty + effective_update(handle, span).float().abs().sum()
        return loss + self.l1_weight * penalty

    def state_dict(self) -> dict[str, object]:
        return {**super().state_dict(), "l1_weight": self.l1_weight}
