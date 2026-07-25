from typing import Any


def select_unpadded_rows(values: Any, attention_mask: Any, limit: int) -> Any:
    if limit <= 0:
        return values.reshape(-1, values.shape[-1])[:0]
    flattened = values.reshape(-1, values.shape[-1])
    mask = attention_mask.reshape(-1)
    if flattened.shape[0] != mask.shape[0]:
        raise ValueError("layer inputs and attention mask must align")
    mask = mask.bool() if hasattr(mask, "bool") else mask.astype(bool)
    return flattened[mask][:limit]


class LayerInputCollector:
    """Capture a bounded, detached set of pre-activation inputs per LoRA layer."""

    def __init__(self, sample_budget_per_layer: int) -> None:
        if sample_budget_per_layer <= 0:
            raise ValueError("anchor sample budget must be positive")
        self.sample_budget = sample_budget_per_layer
        self.samples: dict[str, list[Any]] = {}
        self._counts: dict[str, int] = {}
        self._hooks: list[Any] = []
        self._attention_mask: Any | None = None

    def set_attention_mask(self, attention_mask: Any) -> None:
        self._attention_mask = attention_mask.detach()

    def attach(self, handles: list[Any]) -> None:
        self.remove()
        self.samples = {handle.name: [] for handle in handles}
        self._counts = {handle.name: 0 for handle in handles}
        for handle in handles:

            def capture(
                module: Any, inputs: tuple[Any, ...], name: str = handle.name
            ) -> None:
                del module
                remaining = self.sample_budget - self._counts[name]
                if remaining <= 0 or not inputs:
                    return
                raw = inputs[0].detach()
                values = (
                    select_unpadded_rows(raw, self._attention_mask, remaining)
                    if self._attention_mask is not None
                    else raw.reshape(-1, raw.shape[-1])[:remaining]
                )
                values = values.float().cpu()
                self.samples[name].append(values)
                self._counts[name] += values.shape[0]

            self._hooks.append(handle.layer.register_forward_pre_hook(capture))

    def remove(self) -> None:
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()
