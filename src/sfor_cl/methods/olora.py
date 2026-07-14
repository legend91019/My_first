from dataclasses import dataclass, field

from sfor_cl.methods.base import NoOpStrategy
from sfor_cl.models.lora import CumulativeLora, LoraBlock


@dataclass(slots=True)
class OLoraStrategy(NoOpStrategy):
    weight: float = 0.5
    blocks: dict[str, list[LoraBlock]] = field(default_factory=dict)

    def add_task_block(self, layer: str, block: LoraBlock) -> None:
        self.blocks.setdefault(layer, []).append(block)

    def adapter(self, layer: str) -> CumulativeLora:
        blocks = tuple(self.blocks[layer])
        return CumulativeLora(blocks, len(blocks) - 1)

    def state_dict(self) -> dict[str, object]:
        return {"weight": self.weight, "task_blocks": {name: len(items) for name, items in self.blocks.items()}}
