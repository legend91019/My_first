from typing import Any

from sfor_cl.methods.base import NoOpStrategy
from sfor_cl.models.adapters import iter_peft_lora_handles
from sfor_cl.models.block_mixture import BlockMixtureController
from sfor_cl.models.task_blocks import (
    BlockSpan,
    TaskBlockManager,
    initialize_task_block,
)


class SdLoraStrategy(NoOpStrategy):
    adaptation = "causal_lm_adaptation"
    execution_mode = "task_block_mixture"
    protects_b = True
    bounded_growth = False

    def __init__(self, base_rank: int = 8, gate_initial: float = 0.8) -> None:
        if base_rank <= 0:
            raise ValueError("SD-LoRA rank must be positive")
        if not 0.0 < gate_initial <= 1.0:
            raise ValueError("SD-LoRA gate initialization must be in (0, 1]")
        self.base_rank = base_rank
        self.gate_initial = gate_initial
        self.block_manager = TaskBlockManager()
        self.controllers: dict[str, BlockMixtureController] = {}
        self._restored_gates: dict[str, dict[str, Any]] = {}

    def before_task(self, context: Any) -> None:
        if context.model is None:
            return
        handles = list(iter_peft_lora_handles(context.model))
        if context.task_index > 0:
            for controller in self.controllers.values():
                controller.promote_current()
        self.block_manager.begin_task(
            context.model,
            context.task_index,
            self.base_rank,
            initialize_task_block,
        )
        self.block_manager.snapshot_history(context.model)
        for handle in handles:
            spans = self.block_manager.spans[handle.name]
            current_controller = self.controllers.get(handle.name)
            if current_controller is None:
                restored = self._restored_gates.get(handle.name, {})
                historical_gates = list(restored.get("historical_gates", []))
                restored_current = restored.get("current_gate")
                if restored_current is not None and context.task_index > 0:
                    historical_gates.append(restored_current)
                current_controller = BlockMixtureController(
                    handle,
                    spans,
                    historical_gates=historical_gates,
                    current_gate=handle.a.new_tensor(self.gate_initial),
                )
                handle.layer.add_module("sd_lora_mixture", current_controller)
                current_controller.install()
                self.controllers[handle.name] = current_controller
            else:
                current_controller.start_current(spans, self.gate_initial)
        self._restored_gates.clear()

    def after_task(self, context: Any) -> None:
        if context.model is not None:
            self.block_manager.assert_history_unchanged(context.model)
        self.block_manager.remove_hooks()

    def state_dict(self) -> dict[str, Any]:
        return {
            "base_rank": self.base_rank,
            "gate_initial": self.gate_initial,
            "block_spans": self.block_manager.spans,
            "block_history": self.block_manager.history_state(),
            "gates": {
                name: controller.gate_state()
                for name, controller in self.controllers.items()
            },
        }

    def prepare_model_for_resume(self, model: Any, state: dict[str, Any]) -> None:
        self.load_state_dict(state)
        handles = {handle.name: handle for handle in iter_peft_lora_handles(model)}
        self.controllers = {}
        for name, restored in self._restored_gates.items():
            current = restored.get("current_gate")
            if current is None:
                continue
            handle = handles[name]
            controller = BlockMixtureController(
                handle,
                self.block_manager.spans[name],
                historical_gates=list(restored.get("historical_gates", [])),
                current_gate=current,
            )
            if hasattr(handle.layer, "sd_lora_mixture"):
                delattr(handle.layer, "sd_lora_mixture")
            handle.layer.add_module("sd_lora_mixture", controller)
            controller.install()
            self.controllers[name] = controller
        self._restored_gates.clear()

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.base_rank = int(state.get("base_rank", self.base_rank))
        self.gate_initial = float(state.get("gate_initial", self.gate_initial))
        spans: dict[str, list[BlockSpan]] = {}
        for name, values in state.get("block_spans", {}).items():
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
        self.block_manager.restore_history(state.get("block_history", {}))
        self._restored_gates = dict(state.get("gates", {}))
