import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from sfor_cl.models.adapters import (
    PeftLoraHandle,
    expand_task_lora_block,
    iter_peft_lora_handles,
)


@dataclass(frozen=True, slots=True)
class BlockSpan:
    start: int
    stop: int
    task_index: int

    def __post_init__(self) -> None:
        if self.start < 0 or self.stop <= self.start or self.task_index < 0:
            raise ValueError("invalid task block span")


BlockInitializer = Callable[[Any, Any], None]


def initialize_task_block(a: Any, b: Any) -> None:
    from torch import nn

    nn.init.kaiming_uniform_(a, a=math.sqrt(5))
    b.zero_()


def effective_update(handle: PeftLoraHandle, span: BlockSpan) -> Any:
    scale = float(handle.layer.scaling[handle.adapter_name])
    return (
        handle.b[:, span.start : span.stop]
        @ handle.a[span.start : span.stop]
    ) * scale


class TaskBlockManager:
    def __init__(self) -> None:
        self.spans: dict[str, list[BlockSpan]] = {}
        self._hooks: list[Any] = []
        self._history: dict[str, list[tuple[BlockSpan, Any, Any]]] = {}

    def begin_task(
        self,
        model: Any,
        task_index: int,
        rank: int,
        initializer: BlockInitializer,
        handle_names: set[str] | None = None,
    ) -> None:
        if rank <= 0:
            raise ValueError("task block rank must be positive")
        self.remove_hooks()
        for handle in iter_peft_lora_handles(model):
            if handle_names is not None and handle.name not in handle_names:
                continue
            spans = self.spans.setdefault(handle.name, [])
            if len(spans) != task_index:
                raise RuntimeError(
                    f"{handle.name} has {len(spans)} blocks before task {task_index}"
                )
            if task_index == 0:
                if handle.a.shape[0] != rank:
                    raise RuntimeError(
                        f"{handle.name} initial rank {handle.a.shape[0]} != {rank}"
                    )
                span = BlockSpan(0, handle.a.shape[0], task_index)
            else:
                start, stop = expand_task_lora_block(
                    handle,
                    rank,
                    rank,
                    initializer,
                )
                span = BlockSpan(start, stop, task_index)
            spans.append(span)
            if span.start:
                self._hooks.append(
                    handle.a.register_hook(
                        lambda gradient, stop=span.start: _zero_prefix(
                            gradient, 0, stop
                        )
                    )
                )
                self._hooks.append(
                    handle.b.register_hook(
                        lambda gradient, stop=span.start: _zero_prefix(
                            gradient, 1, stop
                        )
                    )
                )

    def current(self, handle_name: str) -> BlockSpan:
        try:
            return self.spans[handle_name][-1]
        except (KeyError, IndexError) as exc:
            raise KeyError(f"no task block recorded for {handle_name}") from exc

    def snapshot_history(self, model: Any) -> None:
        self._history = {}
        for handle in iter_peft_lora_handles(model):
            snapshots: list[tuple[BlockSpan, Any, Any]] = []
            for span in self.spans.get(handle.name, [])[:-1]:
                snapshots.append(
                    (
                        span,
                        handle.a[span.start : span.stop].detach().cpu().clone(),
                        handle.b[:, span.start : span.stop].detach().cpu().clone(),
                    )
                )
            self._history[handle.name] = snapshots

    def assert_history_unchanged(self, model: Any) -> None:
        import torch

        handles = {handle.name: handle for handle in iter_peft_lora_handles(model)}
        for name, snapshots in self._history.items():
            handle = handles[name]
            for span, expected_a, expected_b in snapshots:
                current_a = handle.a[span.start : span.stop].detach().cpu()
                current_b = handle.b[:, span.start : span.stop].detach().cpu()
                if not torch.equal(current_a, expected_a) or not torch.equal(
                    current_b, expected_b
                ):
                    raise RuntimeError(
                        "historical LoRA block mutated in "
                        f"{name} task {span.task_index}"
                    )

    def history_state(self) -> dict[str, list[tuple[BlockSpan, Any, Any]]]:
        return {
            name: [
                (span, a.detach().cpu().clone(), b.detach().cpu().clone())
                for span, a, b in snapshots
            ]
            for name, snapshots in self._history.items()
        }

    def restore_history(
        self, state: dict[str, list[tuple[BlockSpan, Any, Any]]]
    ) -> None:
        self._history = {
            name: [
                (
                    span
                    if isinstance(span, BlockSpan)
                    else BlockSpan(
                        int(span["start"]),
                        int(span["stop"]),
                        int(span["task_index"]),
                    ),
                    a.detach().cpu().clone(),
                    b.detach().cpu().clone(),
                )
                for span, a, b in snapshots
            ]
            for name, snapshots in state.items()
        }

    def remove_hooks(self) -> None:
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()


def _zero_prefix(gradient: Any, dimension: int, stop: int) -> Any:
    result = gradient.clone()
    if dimension == 0:
        result[:stop].zero_()
    else:
        result[:, :stop].zero_()
    return result
