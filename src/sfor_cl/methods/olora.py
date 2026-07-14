from dataclasses import dataclass, field
from typing import Any

from sfor_cl.methods.base import NoOpStrategy
from sfor_cl.models.adapters import expand_task_lora_block, iter_peft_lora_handles
from sfor_cl.models.lora import CumulativeLora, LoraBlock


@dataclass(slots=True)
class OLoraStrategy(NoOpStrategy):
    weight: float = 0.5
    blocks: dict[str, list[LoraBlock]] = field(default_factory=dict)
    base_rank: int = 8
    _historical_ranks: dict[str, int] = field(default_factory=dict)
    _hooks: list[Any] = field(default_factory=list)

    protects_b = True
    projects_a = False
    applies_wrp = False
    bounded_growth = False

    def add_task_block(self, layer: str, block: LoraBlock) -> None:
        self.blocks.setdefault(layer, []).append(block)

    def adapter(self, layer: str) -> CumulativeLora:
        blocks = tuple(self.blocks[layer])
        return CumulativeLora(blocks, len(blocks) - 1)

    def before_task(self, context: Any) -> None:
        if context.model is None:
            return
        self._hooks.clear()
        for handle in iter_peft_lora_handles(context.model):
            if context.task_index > 0:
                before, _ = expand_task_lora_block(
                    handle, context.optimizer, self.base_rank, self.base_rank
                )
            else:
                before = 0
            self._historical_ranks[handle.name] = before
            if before:
                self._hooks.append(
                    handle.a.register_hook(
                        lambda gradient, rank=before: gradient.index_fill(
                            0,
                            gradient.new_tensor(
                                range(rank), dtype=__import__("torch").long
                            ),
                            0,
                        )
                    )
                )
                self._hooks.append(
                    handle.b.register_hook(
                        lambda gradient, rank=before: gradient.index_fill(
                            1,
                            gradient.new_tensor(
                                range(rank), dtype=__import__("torch").long
                            ),
                            0,
                        )
                    )
                )

    def augment_loss(self, loss: Any, context: Any) -> Any:
        if context.task_index == 0 or context.model is None:
            return loss
        penalty = 0.0
        for handle in iter_peft_lora_handles(context.model):
            rank = self._historical_ranks[handle.name]
            historical = handle.a[:rank].float()
            current = handle.a[rank:].float()
            penalty = penalty + (current @ historical.T).square().sum()
        return loss + self.weight * penalty

    def after_task(self, context: Any) -> None:
        del context
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()

    def state_dict(self) -> dict[str, object]:
        return {
            "weight": self.weight,
            "base_rank": self.base_rank,
            "historical_ranks": self._historical_ranks,
            "task_blocks": {name: len(items) for name, items in self.blocks.items()},
        }
