import math
import time
from typing import Any

from sfor_cl.methods.base import NoOpStrategy
from sfor_cl.models.adapters import iter_peft_lora_handles
from sfor_cl.models.task_blocks import (
    BlockSpan,
    TaskBlockManager,
    initialize_task_block,
)
from sfor_cl.subspaces.dual_gpm import DualGpmBank


def inflora_a_initialization(features: Any, rank: int, projector: Any) -> Any:
    if rank <= 0:
        raise ValueError("InfLoRA rank must be positive")
    import torch

    matrix = torch.as_tensor(features, dtype=torch.float64, device="cpu")
    routing = torch.as_tensor(projector, dtype=torch.float64, device="cpu")
    if matrix.ndim != 2 or routing.shape != (matrix.shape[1], matrix.shape[1]):
        raise ValueError("InfLoRA feature/projector dimensions do not match")
    routed = matrix @ routing
    if not torch.isfinite(routed).all():
        raise ValueError("InfLoRA routed features contain NaN or Inf")
    _, singular, right = torch.linalg.svd(routed, full_matrices=False)
    available = int(torch.count_nonzero(singular > torch.finfo(singular.dtype).eps))
    if available < rank:
        raise RuntimeError(
            f"InfLoRA routed features provide rank {available}, require {rank}"
        )
    return right[:rank].to(dtype=torch.float32)


def inflora_threshold(
    lambda_start: float,
    lambda_end: float,
    task_index: int,
    total_tasks: int,
) -> float:
    if not 0.0 < lambda_start <= lambda_end <= 1.0:
        raise ValueError("InfLoRA thresholds require 0 < start <= end <= 1")
    if task_index < 0 or total_tasks <= 0 or task_index >= total_tasks:
        raise ValueError("invalid InfLoRA task position")
    return lambda_start + (lambda_end - lambda_start) * task_index / total_tasks


class InfLoraStrategy(NoOpStrategy):
    adaptation = "causal_lm_adaptation"
    execution_mode = "dual_gpm_task_blocks"
    protects_b = True
    bounded_growth = False

    def __init__(
        self,
        rank: int = 8,
        lambda_start: float = 0.95,
        lambda_end: float = 0.97,
    ) -> None:
        if rank <= 0:
            raise ValueError("InfLoRA rank must be positive")
        inflora_threshold(lambda_start, lambda_end, 0, 1)
        self.rank = rank
        self.lambda_start = lambda_start
        self.lambda_end = lambda_end
        self.block_manager = TaskBlockManager()
        self.dual_gpm = DualGpmBank()
        self.diagnostics: list[dict[str, Any]] = []

    def before_task(self, context: Any) -> None:
        if context.model is None:
            return
        started = time.perf_counter()
        collect = context.method_data.get("task_feature_collector")
        if collect is None:
            raise RuntimeError("InfLoRA requires a task feature collector")
        features = collect(context.task_name, "pre")
        routed = self.dual_gpm.route_current(features, self.rank)
        self.block_manager.begin_task(
            context.model,
            context.task_index,
            self.rank,
            initialize_task_block,
        )
        import torch

        selected_ranks: dict[str, int] = {}
        with torch.no_grad():
            for handle in iter_peft_lora_handles(context.model):
                span = self.block_manager.current(handle.name)
                matrix = routed[handle.name]
                projector = torch.eye(matrix.shape[1], dtype=torch.float32)
                initialized = inflora_a_initialization(
                    matrix, self.rank, projector
                ) / math.sqrt(3.0)
                handle.a[span.start : span.stop].copy_(
                    initialized.to(handle.a.device, handle.a.dtype)
                )
                handle.b[:, span.start : span.stop].zero_()
                handle.a.requires_grad_(False)
                handle.b.requires_grad_(True)
                selected_ranks[handle.name] = self.rank
        self.block_manager.snapshot_history(context.model)
        self.diagnostics.append(
            {
                "task_index": context.task_index,
                "phase": "pre",
                "selected_ranks": selected_ranks,
                "modes": {
                    name: state.mode for name, state in self.dual_gpm.states.items()
                },
                "matrix_shapes": {
                    name: tuple(matrix.shape) for name, matrix in features.items()
                },
                "svd_count": len(features),
                "duration_seconds": time.perf_counter() - started,
            }
        )

    def after_task(self, context: Any) -> None:
        if context.model is None:
            return
        started = time.perf_counter()
        self.block_manager.assert_history_unchanged(context.model)
        self.block_manager.remove_hooks()
        collect = context.method_data.get("task_feature_collector")
        if collect is None:
            raise RuntimeError("InfLoRA requires a task feature collector")
        features = collect(context.task_name, "post")
        total_tasks = int(context.method_data["total_tasks"])
        threshold = inflora_threshold(
            self.lambda_start,
            self.lambda_end,
            context.task_index,
            total_tasks,
        )
        self.dual_gpm.update(features, threshold)
        self.diagnostics.append(
            {
                "task_index": context.task_index,
                "phase": "post",
                "threshold": threshold,
                "modes": {
                    name: state.mode for name, state in self.dual_gpm.states.items()
                },
                "matrix_shapes": {
                    name: tuple(matrix.shape) for name, matrix in features.items()
                },
                "svd_count": len(features),
                "duration_seconds": time.perf_counter() - started,
            }
        )
        context.method_data["inflora_diagnostics"] = list(self.diagnostics)

    def state_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "lambda_start": self.lambda_start,
            "lambda_end": self.lambda_end,
            "block_spans": self.block_manager.spans,
            "block_history": self.block_manager.history_state(),
            "dual_gpm": self.dual_gpm.state_dict(),
            "diagnostics": self.diagnostics,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.rank = int(state["rank"])
        self.lambda_start = float(state["lambda_start"])
        self.lambda_end = float(state["lambda_end"])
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
        self.dual_gpm = DualGpmBank.from_state_dict(state.get("dual_gpm", {}))
        self.diagnostics = list(state.get("diagnostics", []))
