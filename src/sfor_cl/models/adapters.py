from dataclasses import dataclass
from typing import Any, Iterator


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
        a_module.weight = nn.Parameter(new_a.to(a_module.weight.device, a_module.weight.dtype))
        b_module.weight = nn.Parameter(new_b.to(b_module.weight.device, b_module.weight.dtype))
        a_module.out_features, a_module.in_features = new_a.shape
        b_module.out_features, b_module.in_features = new_b.shape
        self.layer.r[self.adapter_name] = new_a.shape[0]
        self.layer.scaling[self.adapter_name] = self.layer.lora_alpha[self.adapter_name] / new_a.shape[0]


def iter_peft_lora_handles(model: Any, adapter_name: str = "default") -> Iterator[PeftLoraHandle]:
    for name, module in model.named_modules():
        if not name.endswith(("q_proj", "v_proj")):
            continue
        if hasattr(module, "lora_A") and adapter_name in module.lora_A:
            yield PeftLoraHandle(name, module, adapter_name)
