import weakref
from collections.abc import Sequence
from typing import Any

from torch import nn

from sfor_cl.models.adapters import PeftLoraHandle
from sfor_cl.models.task_blocks import BlockSpan


def sd_mixture_delta(
    values: Any,
    historical: Sequence[tuple[Any, Any, Any]],
    current: tuple[Any, Any, Any] | None,
    *,
    scale: float,
) -> Any:
    import torch
    import torch.nn.functional as functional

    result = None
    for a, b, gate in historical:
        norm = a.float().norm() * b.float().norm()
        if not torch.isfinite(norm) or norm.item() <= 0.0:
            raise FloatingPointError("SD-LoRA historical direction has invalid norm")
        if not torch.isfinite(gate).all():
            raise FloatingPointError("SD-LoRA historical gate is non-finite")
        delta = functional.linear(functional.linear(values, a), b)
        contribution = gate * delta / norm.to(delta.dtype)
        result = contribution if result is None else result + contribution
    if current is not None:
        a, b, gate = current
        if not torch.isfinite(gate).all():
            raise FloatingPointError("SD-LoRA current gate is non-finite")
        contribution = gate * functional.linear(functional.linear(values, a), b)
        result = contribution if result is None else result + contribution
    if result is None:
        raise RuntimeError("SD-LoRA mixture has no task blocks")
    if not torch.isfinite(result).all():
        raise FloatingPointError("SD-LoRA mixture delta is non-finite")
    return result * scale


class CachingDropout(nn.Module):
    def __init__(self, wrapped: nn.Module) -> None:
        super().__init__()
        self.wrapped = wrapped
        self.last_output: Any | None = None

    def forward(self, values: Any) -> Any:
        output = self.wrapped(values)
        self.last_output = output
        return output


class BlockMixtureController(nn.Module):
    def __init__(
        self,
        handle: PeftLoraHandle,
        spans: Sequence[BlockSpan],
        historical_gates: Sequence[Any],
        current_gate: Any,
    ) -> None:
        import torch
        super().__init__()
        self.handle = handle
        self.spans = list(spans)
        self.historical_gates = nn.ParameterList(
            [
                nn.Parameter(
                    torch.as_tensor(gate).detach().clone(), requires_grad=False
                )
                for gate in historical_gates
            ]
        )
        self.current_gate = nn.Parameter(
            torch.as_tensor(current_gate).detach().clone()
        )
        self._dropout_ref: weakref.ReferenceType[Any] | None = None
        self._hook: Any | None = None

    def install(self) -> None:
        if self._hook is not None:
            return
        layer = self.handle.layer
        dropout = layer.lora_dropout[self.handle.adapter_name]
        if not hasattr(dropout, "last_output"):
            dropout = CachingDropout(dropout)
            layer.lora_dropout[self.handle.adapter_name] = dropout
        self._dropout_ref = weakref.ref(dropout)
        self._hook = layer.register_forward_hook(self._replace_delta)

    def promote_current(self) -> None:
        import torch

        if self.current_gate is None:
            raise RuntimeError("SD-LoRA current gate already promoted")
        if not self.spans:
            raise RuntimeError("SD-LoRA cannot promote a block without a span")
        span = self.spans[-1]
        a = self.handle.a[span.start : span.stop]
        b = self.handle.b[:, span.start : span.stop]
        norm = a.float().norm() * b.float().norm()
        if not torch.isfinite(norm) or norm.item() <= 0.0:
            raise FloatingPointError("SD-LoRA current direction has invalid norm")
        gate = nn.Parameter(
            (self.current_gate.detach().float() * norm).to(self.current_gate.dtype),
            requires_grad=False,
        )
        self.register_parameter("current_gate", None)
        self.historical_gates.append(gate)

    def start_current(self, spans: Sequence[BlockSpan], initial: float) -> None:
        import torch
        if self.current_gate is not None:
            raise RuntimeError("promote SD-LoRA current gate before starting a task")
        self.spans = list(spans)
        reference = self.historical_gates[0]
        self.current_gate = nn.Parameter(
            torch.tensor(initial, device=reference.device, dtype=reference.dtype)
        )

    def gate_state(self) -> dict[str, Any]:
        return {
            "historical_gates": [
                gate.detach().cpu().clone() for gate in self.historical_gates
            ],
            "current_gate": (
                None
                if self.current_gate is None
                else self.current_gate.detach().cpu().clone()
            ),
        }

    def _replace_delta(self, module: Any, inputs: tuple[Any, ...], output: Any) -> Any:
        del module, inputs
        dropout = None if self._dropout_ref is None else self._dropout_ref()
        if dropout is None or dropout.last_output is None:
            raise RuntimeError("SD-LoRA did not observe the PEFT dropout input")
        values = dropout.last_output.to(self.handle.a.dtype)
        dropout.last_output = None
        scale = float(self.handle.layer.scaling[self.handle.adapter_name])
        default = _block_delta(values, self.handle.a, self.handle.b) * scale
        historical = []
        historical_spans = self.spans if self.current_gate is None else self.spans[:-1]
        if len(historical_spans) != len(self.historical_gates):
            raise RuntimeError("SD-LoRA span and historical-gate counts differ")
        for span, gate in zip(
            historical_spans, self.historical_gates, strict=True
        ):
            historical.append(
                (
                    self.handle.a[span.start : span.stop],
                    self.handle.b[:, span.start : span.stop],
                    gate,
                )
            )
        current = None
        if self.current_gate is not None:
            span = self.spans[-1]
            current = (
                self.handle.a[span.start : span.stop],
                self.handle.b[:, span.start : span.stop],
                self.current_gate,
            )
        replacement = sd_mixture_delta(
            values, historical, current, scale=scale
        )
        return output - default.to(output.dtype) + replacement.to(output.dtype)


def _block_delta(values: Any, a: Any, b: Any) -> Any:
    import torch.nn.functional as functional

    return functional.linear(functional.linear(values, a), b)
