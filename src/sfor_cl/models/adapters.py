import math
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any


def expanded_lora_scaling(
    *, previous_scaling: float, alpha: float, new_rank: int
) -> float:
    if not math.isfinite(previous_scaling) or previous_scaling <= 0:
        raise ValueError("previous LoRA scaling must be finite and positive")
    if not math.isfinite(alpha) or alpha <= 0 or new_rank <= 0:
        raise ValueError("LoRA alpha and expanded rank must be positive")
    return previous_scaling


@dataclass(slots=True)
class PeftLoraHandle:
    name: str
    layer: Any
    adapter_name: str = "default"

    @property
    def a(self) -> Any:
        return self.layer.lora_A[self.adapter_name].weight

    @property
    def b(self) -> Any:
        return self.layer.lora_B[self.adapter_name].weight

    def set_trainable(self, a: bool, b: bool) -> None:
        self.a.requires_grad_(a)
        self.b.requires_grad_(b)

    def replace_rank(self, new_a: Any, new_b: Any) -> None:
        try:
            from torch import nn
        except ImportError as exc:
            raise RuntimeError("PyTorch is required to replace LoRA rank") from exc
        a_module = self.layer.lora_A[self.adapter_name]
        b_module = self.layer.lora_B[self.adapter_name]
        previous_scaling = float(self.layer.scaling[self.adapter_name])
        a_module.weight = nn.Parameter(
            new_a.to(a_module.weight.device, a_module.weight.dtype)
        )
        b_module.weight = nn.Parameter(
            new_b.to(b_module.weight.device, b_module.weight.dtype)
        )
        a_module.out_features, a_module.in_features = new_a.shape
        b_module.out_features, b_module.in_features = new_b.shape
        self.layer.r[self.adapter_name] = new_a.shape[0]
        self.layer.scaling[self.adapter_name] = expanded_lora_scaling(
            previous_scaling=previous_scaling,
            alpha=float(self.layer.lora_alpha[self.adapter_name]),
            new_rank=new_a.shape[0],
        )


def iter_peft_lora_handles(
    model: Any, adapter_name: str = "default"
) -> Iterator[PeftLoraHandle]:
    for name, module in model.named_modules():
        if not name.endswith(("q_proj", "v_proj")):
            continue
        if hasattr(module, "lora_A") and adapter_name in module.lora_A:
            yield PeftLoraHandle(name, module, adapter_name)


def _replace_optimizer_parameter(
    optimizer: Any, old: Any, new: Any, dimension: int, added: int
) -> None:
    for group in optimizer.param_groups:
        group["params"] = [
            new if parameter is old else parameter for parameter in group["params"]
        ]
    old_state = optimizer.state.pop(old, {})
    new_state: dict[str, Any] = {}
    for key, value in old_state.items():
        if getattr(value, "shape", None) == old.shape:
            pad_shape = list(value.shape)
            pad_shape[dimension] = added
            import torch

            padding = torch.zeros(pad_shape, device=value.device, dtype=value.dtype)
            new_state[key] = torch.cat((value, padding), dim=dimension)
        else:
            new_state[key] = value
    if new_state:
        optimizer.state[new] = new_state


def expand_peft_rank(
    handle: PeftLoraHandle,
    optimizer: Any,
    requested_delta: int,
    max_rank: int,
    seed: int,
) -> tuple[int, int, int]:
    try:
        import torch
        from torch import nn
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for rank expansion") from exc
    old_a = handle.a
    old_b = handle.b
    previous_scaling = float(handle.layer.scaling[handle.adapter_name])
    rank_before = old_a.shape[0]
    actual = min(requested_delta, max_rank - rank_before)
    if actual <= 0:
        return rank_before, 0, rank_before
    generator = torch.Generator(device=old_b.device).manual_seed(seed)
    candidate = torch.randn(
        old_b.shape[0],
        actual,
        generator=generator,
        device=old_b.device,
        dtype=torch.float32,
    )
    historical = old_b.detach().float()
    if historical.shape[1]:
        basis = torch.linalg.qr(historical, mode="reduced").Q
        candidate = candidate - basis @ (basis.T @ candidate)
    new_columns = torch.linalg.qr(candidate, mode="reduced").Q[:, :actual]
    new_a_data = torch.cat(
        (old_a.detach(), old_a.new_zeros((actual, old_a.shape[1]))), dim=0
    )
    new_b_data = torch.cat((old_b.detach(), new_columns.to(old_b.dtype)), dim=1)
    new_a = nn.Parameter(new_a_data, requires_grad=True)
    new_b = nn.Parameter(new_b_data, requires_grad=True)
    a_module = handle.layer.lora_A[handle.adapter_name]
    b_module = handle.layer.lora_B[handle.adapter_name]
    a_module.weight = new_a
    b_module.weight = new_b
    a_module.out_features = new_a.shape[0]
    b_module.in_features = new_b.shape[1]
    handle.layer.r[handle.adapter_name] = new_a.shape[0]
    handle.layer.scaling[handle.adapter_name] = expanded_lora_scaling(
        previous_scaling=previous_scaling,
        alpha=float(handle.layer.lora_alpha[handle.adapter_name]),
        new_rank=new_a.shape[0],
    )
    _replace_optimizer_parameter(optimizer, old_a, new_a, 0, actual)
    _replace_optimizer_parameter(optimizer, old_b, new_b, 1, actual)
    return rank_before, actual, rank_before + actual


def expand_task_lora_block(
    handle: PeftLoraHandle,
    optimizer: Any,
    block_rank: int,
    base_rank: int,
) -> tuple[int, int]:
    try:
        import torch
        from torch import nn
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for task-wise LoRA expansion") from exc
    old_a = handle.a
    old_b = handle.b
    previous_scaling = float(handle.layer.scaling[handle.adapter_name])
    rank_before = old_a.shape[0]
    new_a_rows = old_a.new_empty((block_rank, old_a.shape[1]))
    nn.init.kaiming_uniform_(new_a_rows, a=math.sqrt(5))
    new_b_columns = old_b.new_zeros((old_b.shape[0], block_rank))
    new_a = nn.Parameter(
        torch.cat((old_a.detach(), new_a_rows), dim=0), requires_grad=True
    )
    new_b = nn.Parameter(
        torch.cat((old_b.detach(), new_b_columns), dim=1), requires_grad=True
    )
    a_module = handle.layer.lora_A[handle.adapter_name]
    b_module = handle.layer.lora_B[handle.adapter_name]
    a_module.weight = new_a
    b_module.weight = new_b
    a_module.out_features = new_a.shape[0]
    b_module.in_features = new_b.shape[1]
    handle.layer.r[handle.adapter_name] = new_a.shape[0]
    handle.layer.scaling[handle.adapter_name] = expanded_lora_scaling(
        previous_scaling=previous_scaling,
        alpha=float(handle.layer.lora_alpha[handle.adapter_name]),
        new_rank=new_a.shape[0],
    )
    _replace_optimizer_parameter(optimizer, old_a, new_a, 0, block_rank)
    _replace_optimizer_parameter(optimizer, old_b, new_b, 1, block_rank)
    return rank_before, rank_before + block_rank
