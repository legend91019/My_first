from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from sfor_cl.methods.base import NoOpStrategy


@dataclass(frozen=True, slots=True)
class LwfDiagnostics:
    ce: float
    raw_kl: float
    weighted_kl: float
    ratio: float

    def values(self) -> tuple[float, float, float, float]:
        return self.ce, self.raw_kl, self.weighted_kl, self.ratio


def teacher_forward(
    model: Any, teacher_parameters: dict[str, Any], batch: dict[str, Any]
) -> Any:
    import torch
    from torch.func import functional_call

    was_training = model.training
    model.eval()
    component_bank = getattr(model, "cl_lora_components", None)
    teacher_scope = getattr(component_bank, "teacher_scope", None)
    try:
        with torch.no_grad():
            if callable(teacher_scope):
                with teacher_scope():
                    return functional_call(
                        model,
                        teacher_parameters,
                        (),
                        batch,
                        strict=False,
                    )
            return functional_call(
                model,
                teacher_parameters,
                (),
                batch,
                strict=False,
            )
    finally:
        model.train(was_training)


def masked_token_kl(
    student_logits: Any,
    teacher_logits: Any,
    labels: Any,
    temperature: float,
) -> Any:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    import torch.nn.functional as functional

    active = labels[:, 1:].ne(-100)
    student = student_logits[:, :-1][active]
    teacher = teacher_logits[:, :-1][active]
    if student.numel() == 0:
        return student_logits.sum() * 0.0
    return (
        functional.kl_div(
            functional.log_softmax(student / temperature, dim=-1),
            functional.softmax(teacher / temperature, dim=-1),
            reduction="batchmean",
        )
        * temperature**2
    )


def distillation_kl(
    student_logits: NDArray[np.floating],
    teacher_logits: NDArray[np.floating],
    temperature: float,
) -> float:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    student = np.asarray(student_logits, dtype=np.float64)
    teacher = np.asarray(teacher_logits, dtype=np.float64)
    if student.shape != teacher.shape or student.ndim < 1:
        raise ValueError("student and teacher logits must share a shape")
    scaled_student = student / temperature
    scaled_teacher = teacher / temperature
    scaled_student -= np.max(scaled_student, axis=-1, keepdims=True)
    scaled_teacher -= np.max(scaled_teacher, axis=-1, keepdims=True)
    student_prob = np.exp(scaled_student)
    teacher_prob = np.exp(scaled_teacher)
    student_prob /= np.sum(student_prob, axis=-1, keepdims=True)
    teacher_prob /= np.sum(teacher_prob, axis=-1, keepdims=True)
    epsilon = np.finfo(np.float64).eps
    divergence = teacher_prob * (
        np.log(teacher_prob + epsilon) - np.log(student_prob + epsilon)
    )
    return float(np.mean(np.sum(divergence, axis=-1)) * temperature**2)


class LwfStrategy(NoOpStrategy):
    adaptation = "lora"
    execution_mode = "sequential_distillation"

    def __init__(self, temperature: float = 2.0, weight: float = 1.0) -> None:
        self.temperature = temperature
        self.weight = weight
        self.teacher_parameters: dict[str, Any] = {}
        self._pending_diagnostics: list[tuple[float, float, float]] = []

    def before_task(self, context: Any) -> None:
        context.method_data["task_lwf_diagnostics_start"] = len(
            context.method_data.get("lwf_diagnostics", ())
        )
        if context.task_index == 0:
            self.teacher_parameters = {}
            return
        self.teacher_parameters = {
            name: parameter.detach().clone()
            for name, parameter in context.model.named_parameters()
            if parameter.requires_grad
        }

    def augment_loss(self, loss: Any, context: Any) -> Any:
        callback = context.method_data.get("distillation_loss")
        raw_kl = (
            loss.new_zeros(())
            if context.task_index == 0 or callback is None
            else callback(self.temperature)
        )
        weighted_kl = self.weight * raw_kl
        self._pending_diagnostics.append(
            (
                float(loss.detach().item()),
                float(raw_kl.detach().item()),
                float(weighted_kl.detach().item()),
            )
        )
        return loss + weighted_kl

    def after_optimizer_step(self, context: Any) -> None:
        if not self._pending_diagnostics:
            raise RuntimeError("LwF optimizer step has no loss diagnostics")
        count = len(self._pending_diagnostics)
        ce = sum(item[0] for item in self._pending_diagnostics) / count
        raw_kl = sum(item[1] for item in self._pending_diagnostics) / count
        weighted_kl = sum(item[2] for item in self._pending_diagnostics) / count
        denominator = max(abs(ce), np.finfo(np.float64).eps)
        diagnostics = LwfDiagnostics(ce, raw_kl, weighted_kl, weighted_kl / denominator)
        if not all(np.isfinite(value) for value in diagnostics.values()):
            raise FloatingPointError("non-finite LwF diagnostics")
        context.method_data.setdefault("lwf_diagnostics", []).append(diagnostics)
        self._pending_diagnostics.clear()

    def state_dict(self) -> dict[str, Any]:
        return {
            "temperature": self.temperature,
            "weight": self.weight,
            "teacher_parameters": self.teacher_parameters,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.temperature = float(state["temperature"])
        self.weight = float(state["weight"])
        self.teacher_parameters = dict(state.get("teacher_parameters", {}))
