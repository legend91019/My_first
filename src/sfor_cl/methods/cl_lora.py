import math
import re
import weakref
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import torch
import torch.nn.functional as functional
from torch import nn

from sfor_cl.methods.base import NoOpStrategy
from sfor_cl.models.adapters import PeftLoraHandle, iter_peft_lora_handles
from sfor_cl.models.block_mixture import CachingDropout
from sfor_cl.models.task_blocks import (
    BlockSpan,
    TaskBlockManager,
    initialize_task_block,
)

_LAYER_PATTERN = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")


def split_transformer_layers(
    names: Sequence[str],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    depths: dict[str, int] = {}
    for name in names:
        match = _LAYER_PATTERN.search(name)
        if match is None:
            raise ValueError(f"cannot parse transformer depth from {name}")
        depths[name] = int(match.group(1))
    ordered_depths = sorted(set(depths.values()))
    cutoff = math.ceil(len(ordered_depths) / 2)
    general_depths = set(ordered_depths[:cutoff])
    ordered = tuple(sorted(names, key=lambda name: (depths[name], name)))
    return (
        tuple(name for name in ordered if depths[name] in general_depths),
        tuple(name for name in ordered if depths[name] not in general_depths),
    )


def shared_gradient_weights(previous_b: Any) -> Any:
    weights = previous_b.float().norm(dim=1)
    return weights.numel() * weights / weights.sum().clamp_min(1e-12)


def answer_token_hidden_mse(
    student_hidden: Any, teacher_hidden: Any, labels: Any
) -> Any:
    if student_hidden.shape != teacher_hidden.shape or student_hidden.ndim != 3:
        raise ValueError("CL-LoRA student and teacher hidden states must match")
    active = labels.ne(-100)
    student = student_hidden[active]
    teacher = teacher_hidden[active]
    if student.numel() == 0:
        return student_hidden.sum() * 0.0
    return (student.float() - teacher.float()).square().sum(dim=-1).mean()


class ClComponentBank(nn.Module):  # type: ignore[misc]
    current: Any | None

    def __init__(self, width: int) -> None:
        super().__init__()
        if width <= 0:
            raise ValueError("CL-LoRA requires specific Q/V components")
        self.width = width
        self.historical = nn.ParameterList()
        self.register_parameter("current", None)
        self.teacher_components_only = False

    def start_task(self, seed: int, task_index: int, reference: Any) -> None:
        del seed, task_index
        if self.current is not None:
            current = self.current
            self.register_parameter("current", None)
            current.requires_grad_(False)
            self.historical.append(current)
        values = torch.zeros(self.width, dtype=torch.float32)
        self.current = nn.Parameter(values.to(reference.device, reference.dtype))

    def mixture_weights(self, component_index: int = 0) -> Any:
        gates = list(self.historical)
        if self.current is not None and not self.teacher_components_only:
            gates.append(self.current)
        if not gates:
            raise RuntimeError("CL-LoRA component bank has no task components")
        logits = torch.stack([gate[component_index].float() for gate in gates])
        return functional.softmax(logits, dim=0)

    @contextmanager
    def teacher_scope(self) -> Iterator[None]:
        previous = self.teacher_components_only
        self.teacher_components_only = True
        try:
            yield
        finally:
            self.teacher_components_only = previous

    def orthogonality_penalty(self) -> Any:
        if self.current is None or not self.historical:
            reference = self.current
            if reference is None:
                raise RuntimeError("CL-LoRA component bank has no current task")
            return reference.new_zeros(())
        current = functional.normalize(self.current.float(), dim=0)
        penalty = current.new_zeros(())
        for historical in self.historical:
            previous = functional.normalize(historical.float(), dim=0)
            penalty = penalty + torch.dot(previous, current).abs()
        return penalty

    def component_state(self) -> dict[str, Any]:
        return {
            "width": self.width,
            "historical": [item.detach().cpu().clone() for item in self.historical],
            "current": (
                None if self.current is None else self.current.detach().cpu().clone()
            ),
        }


class _SpecificController(nn.Module):  # type: ignore[misc]
    def __init__(
        self,
        handle: PeftLoraHandle,
        spans: Sequence[BlockSpan],
        component_bank: ClComponentBank,
        component_index: int,
    ) -> None:
        super().__init__()
        self.handle = handle
        self.spans = list(spans)
        self.component_index = component_index
        self._bank_ref = weakref.ref(component_bank)
        self._dropout_ref: weakref.ReferenceType[Any] | None = None
        self._hook: Any | None = None

    def install(self) -> None:
        if self._hook is not None:
            return
        layer = self.handle.layer
        dropout = layer.lora_dropout[self.handle.adapter_name]
        if not isinstance(dropout, CachingDropout):
            dropout = CachingDropout(dropout)
            layer.lora_dropout[self.handle.adapter_name] = dropout
        self._dropout_ref = weakref.ref(dropout)
        self._hook = layer.register_forward_hook(self._replace)

    def _replace(self, module: Any, inputs: tuple[Any, ...], output: Any) -> Any:
        del module, inputs
        bank = self._bank_ref()
        dropout = None if self._dropout_ref is None else self._dropout_ref()
        if bank is None or dropout is None or dropout.last_output is None:
            raise RuntimeError("CL-LoRA specific controller is detached")
        values = dropout.last_output.to(self.handle.a.dtype)
        dropout.last_output = None
        scale = float(self.handle.layer.scaling[self.handle.adapter_name])
        default = (
            functional.linear(functional.linear(values, self.handle.a), self.handle.b)
            * scale
        )
        gates = list(bank.historical)
        spans = list(self.spans)
        if bank.current is not None and not bank.teacher_components_only:
            gates.append(bank.current)
        elif bank.teacher_components_only:
            spans = spans[: len(gates)]
        if len(gates) != len(spans):
            raise RuntimeError("CL-LoRA component and block counts differ")
        replacement = default.new_zeros(default.shape)
        weights = bank.mixture_weights(self.component_index).to(default.device)
        for span, weight in zip(spans, weights, strict=True):
            block = functional.linear(
                functional.linear(values, self.handle.a[span.start : span.stop]),
                self.handle.b[:, span.start : span.stop],
            )
            replacement = replacement + weight.to(block.dtype) * block
        return (
            output - default.to(output.dtype) + (replacement * scale).to(output.dtype)
        )


class ClLoraStrategy(NoOpStrategy):
    adaptation = "causal_lm_adaptation"
    execution_mode = "shared_specific_kd"

    def __init__(
        self,
        rank: int = 8,
        temperature: float = 2.0,
        kd_weight: float = 5.0,
        specific_orthogonality_weight: float = 1e-4,
        seed: int = 42,
    ) -> None:
        self.rank = rank
        self.temperature = temperature
        self.kd_weight = kd_weight
        self.specific_orthogonality_weight = specific_orthogonality_weight
        self.seed = seed
        self.block_manager = TaskBlockManager()
        self.component_bank: ClComponentBank | None = None
        self.controllers: dict[str, _SpecificController] = {}
        self.general_names: tuple[str, ...] = ()
        self.specific_names: tuple[str, ...] = ()
        self.previous_general_b: dict[str, Any] = {}
        self.teacher_parameters: dict[str, Any] = {}

    def specific_handles(self, model: Any) -> list[PeftLoraHandle]:
        names = set(self.specific_names)
        return [
            handle for handle in iter_peft_lora_handles(model) if handle.name in names
        ]

    def before_task(self, context: Any) -> None:
        handles = list(iter_peft_lora_handles(context.model))
        by_name = {handle.name: handle for handle in handles}
        if not self.general_names:
            self.general_names, self.specific_names = split_transformer_layers(
                tuple(by_name)
            )
        if context.task_index > 0:
            self.teacher_parameters = {
                name: parameter.detach().clone()
                for name, parameter in context.model.named_parameters()
                if parameter.requires_grad
            }
            self.previous_general_b = {
                name: by_name[name].b.detach().clone() for name in self.general_names
            }
        for name in self.general_names:
            handle = by_name[name]
            if context.task_index == 0:
                _initialize_general_a(handle, self.rank, self.seed)
            handle.a.requires_grad_(False)
            handle.b.requires_grad_(True)
        self.block_manager.begin_task(
            context.model,
            context.task_index,
            self.rank,
            initialize_task_block,
            set(self.specific_names),
        )
        self.block_manager.snapshot_history(context.model)
        reference = by_name[self.specific_names[0]].a
        if self.component_bank is None:
            self.component_bank = ClComponentBank(len(self.specific_names))
            context.model.add_module("cl_lora_components", self.component_bank)
        self.component_bank.start_task(self.seed, context.task_index, reference)
        for index, name in enumerate(self.specific_names):
            controller = self.controllers.get(name)
            spans = self.block_manager.spans[name]
            if controller is None:
                controller = _SpecificController(
                    by_name[name], spans, self.component_bank, index
                )
                by_name[name].layer.add_module("cl_lora_mixture", controller)
                controller.install()
                self.controllers[name] = controller
            else:
                controller.spans = list(spans)

    def backward(self, loss: Any, context: Any, divisor: int) -> None:
        if self.component_bank is None:
            raise RuntimeError("CL-LoRA component bank is not initialized")
        orthogonality = (
            self.specific_orthogonality_weight
            * self.component_bank.orthogonality_penalty()
            / divisor
        )
        kd_parameters: list[Any] = []
        kd_gradients: list[Any | None] = []
        general_parameter_names: dict[int, str] = {}
        if context.task_index > 0:
            callback = context.method_data.get("distillation_loss")
            if callback is None:
                raise RuntimeError("CL-LoRA requires hidden feature distillation")
            handles = {
                handle.name: handle for handle in iter_peft_lora_handles(context.model)
            }
            general_parameter_names = {
                id(handles[name].b): name for name in self.general_names
            }
            kd_parameters = [
                parameter
                for parameter in context.model.parameters()
                if parameter.requires_grad
            ]
            kd_loss = self.kd_weight * callback(self.temperature) / divisor
            kd_gradients = list(
                torch.autograd.grad(
                    kd_loss,
                    kd_parameters,
                    retain_graph=True,
                    allow_unused=True,
                )
            )
        (loss / divisor + orthogonality).backward()
        if context.task_index > 0:
            for parameter, gradient in zip(kd_parameters, kd_gradients, strict=True):
                if gradient is None:
                    continue
                name = general_parameter_names.get(id(parameter))
                if name is not None:
                    weights = shared_gradient_weights(self.previous_general_b[name]).to(
                        gradient.device, gradient.dtype
                    )
                    gradient = gradient * weights.unsqueeze(1)
                if parameter.grad is None:
                    parameter.grad = gradient.detach().clone()
                else:
                    parameter.grad.add_(gradient)

    def after_task(self, context: Any) -> None:
        self.block_manager.assert_history_unchanged(context.model)
        self.block_manager.remove_hooks()

    def state_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "temperature": self.temperature,
            "kd_weight": self.kd_weight,
            "specific_orthogonality_weight": self.specific_orthogonality_weight,
            "seed": self.seed,
            "general_names": self.general_names,
            "specific_names": self.specific_names,
            "specific_spans": self.block_manager.spans,
            "specific_history": self.block_manager.history_state(),
            "components": (
                None
                if self.component_bank is None
                else self.component_bank.component_state()
            ),
            "previous_general_b": self.previous_general_b,
            "teacher_parameters": self.teacher_parameters,
        }

    def prepare_model_for_resume(self, model: Any, state: dict[str, Any]) -> None:
        self.rank = int(state["rank"])
        self.temperature = float(state["temperature"])
        self.kd_weight = float(state["kd_weight"])
        self.specific_orthogonality_weight = float(
            state["specific_orthogonality_weight"]
        )
        self.seed = int(state["seed"])
        self.general_names = tuple(state.get("general_names", ()))
        self.specific_names = tuple(state.get("specific_names", ()))
        self.block_manager.spans = _block_spans(state.get("specific_spans", {}))
        self.block_manager.restore_history(state.get("specific_history", {}))
        components = state.get("components")
        if components is None:
            return
        handles = {handle.name: handle for handle in iter_peft_lora_handles(model)}
        reference = handles[self.specific_names[0]].a
        bank = ClComponentBank(int(components["width"]))
        for value in components["historical"]:
            bank.historical.append(
                nn.Parameter(
                    value.to(reference.device, reference.dtype), requires_grad=False
                )
            )
        current = components.get("current")
        if current is not None:
            bank.current = nn.Parameter(
                current.to(reference.device, reference.dtype), requires_grad=True
            )
        if hasattr(model, "cl_lora_components"):
            delattr(model, "cl_lora_components")
        model.add_module("cl_lora_components", bank)
        self.component_bank = bank
        self.controllers = {}
        for index, name in enumerate(self.specific_names):
            handle = handles[name]
            controller = _SpecificController(
                handle, self.block_manager.spans[name], bank, index
            )
            if hasattr(handle.layer, "cl_lora_mixture"):
                delattr(handle.layer, "cl_lora_mixture")
            handle.layer.add_module("cl_lora_mixture", controller)
            controller.install()
            self.controllers[name] = controller

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.rank = int(state["rank"])
        self.temperature = float(state["temperature"])
        self.kd_weight = float(state["kd_weight"])
        self.specific_orthogonality_weight = float(
            state["specific_orthogonality_weight"]
        )
        self.seed = int(state["seed"])
        self.general_names = tuple(state.get("general_names", ()))
        self.specific_names = tuple(state.get("specific_names", ()))
        self.block_manager.spans = _block_spans(state.get("specific_spans", {}))
        self.block_manager.restore_history(state.get("specific_history", {}))
        self.previous_general_b = dict(state.get("previous_general_b", {}))
        self.teacher_parameters = dict(state.get("teacher_parameters", {}))


def _initialize_general_a(handle: PeftLoraHandle, rank: int, seed: int) -> None:
    stable_offset = sum(handle.name.encode("utf-8"))
    generator = torch.Generator(device="cpu").manual_seed(seed + stable_offset)
    candidate = torch.randn(handle.a.shape[1], rank, generator=generator)
    basis = torch.linalg.qr(candidate, mode="reduced").Q.T
    with torch.no_grad():
        handle.a.copy_(basis.to(handle.a.device, handle.a.dtype))


def _block_spans(state: Any) -> dict[str, list[BlockSpan]]:
    return {
        name: [
            value
            if isinstance(value, BlockSpan)
            else BlockSpan(
                int(value["start"]), int(value["stop"]), int(value["task_index"])
            )
            for value in values
        ]
        for name, values in dict(state).items()
    }
