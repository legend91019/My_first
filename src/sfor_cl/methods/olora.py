from dataclasses import dataclass, field
from typing import Any, cast

from sfor_cl.methods.base import NoOpStrategy
from sfor_cl.models.adapters import iter_peft_lora_handles
from sfor_cl.models.lora import CumulativeLora, LoraBlock
from sfor_cl.models.task_blocks import (
    BlockSpan,
    TaskBlockManager,
    initialize_task_block,
)


def olora_penalty(historical_a: Any, current_a: Any) -> Any:
    if historical_a.numel() == 0:
        return current_a.new_zeros(())
    return (historical_a @ current_a.T).abs().sum()


@dataclass(slots=True)
class OLoraStrategy(NoOpStrategy):
    weight: float = 0.5
    blocks: dict[str, list[LoraBlock]] = field(default_factory=dict)
    base_rank: int = 8
    _historical_ranks: dict[str, int] = field(default_factory=dict)
    block_manager: TaskBlockManager = field(
        default_factory=TaskBlockManager, init=False, repr=False
    )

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
        self.block_manager.begin_task(
            context.model,
            context.task_index,
            self.base_rank,
            initialize_task_block,
        )
        self.block_manager.snapshot_history(context.model)
        for handle in iter_peft_lora_handles(context.model):
            self._historical_ranks[handle.name] = self.block_manager.current(
                handle.name
            ).start

    def augment_loss(self, loss: Any, context: Any) -> Any:
        if context.task_index == 0 or context.model is None:
            return loss
        penalty = 0.0
        for handle in iter_peft_lora_handles(context.model):
            span = self.block_manager.current(handle.name)
            historical = handle.a[: span.start].float()
            current = handle.a[span.start : span.stop].float()
            penalty = penalty + olora_penalty(historical, current)
        return loss + self.weight * penalty

    def after_task(self, context: Any) -> None:
        if context.model is not None:
            self.block_manager.assert_history_unchanged(context.model)
        self.block_manager.remove_hooks()

    def state_dict(self) -> dict[str, object]:
        return {
            "weight": self.weight,
            "base_rank": self.base_rank,
            "historical_ranks": self._historical_ranks,
            "task_blocks": {name: len(items) for name, items in self.blocks.items()},
            "block_spans": self.block_manager.spans,
            "block_history": self.block_manager.history_state(),
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        self.weight = float(cast(float, state["weight"]))
        self.base_rank = int(cast(int, state["base_rank"]))
        self._historical_ranks = dict(
            cast(dict[str, int], state.get("historical_ranks", {}))
        )
        spans: dict[str, list[BlockSpan]] = {}
        raw_spans = cast(dict[str, list[Any]], state.get("block_spans", {}))
        for name, values in raw_spans.items():
            spans[name] = [
                value
                if isinstance(value, BlockSpan)
                else BlockSpan(
                    int(value["start"]),
                    int(value["stop"]),
                    int(value["task_index"]),
                )
                for value in values
            ]
        self.block_manager.spans = spans
        history = cast(
            dict[str, list[tuple[BlockSpan, Any, Any]]],
            state.get("block_history", {}),
        )
        self.block_manager.restore_history(history)
