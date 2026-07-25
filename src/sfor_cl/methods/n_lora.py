"""N-LoRA with a sparsity penalty on the current task's effective ``B @ A``."""

from typing import Any

from sfor_cl.methods.olora import OLoraStrategy
from sfor_cl.models.adapters import iter_peft_lora_handles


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
            historical_rank = self._historical_ranks.get(handle.name, 0)
            current_a = handle.a[historical_rank:].float()
            current_b = handle.b[:, historical_rank:].float()
            if current_a.numel() == 0 or current_b.numel() == 0:
                continue
            scaling = float(handle.layer.scaling[handle.adapter_name])
            penalty = penalty + (current_b @ current_a).mul(scaling).abs().sum()
        return loss + self.l1_weight * penalty

    def state_dict(self) -> dict[str, object]:
        return {**super().state_dict(), "l1_weight": self.l1_weight}
