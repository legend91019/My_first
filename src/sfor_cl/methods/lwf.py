from typing import Any

import numpy as np
from numpy.typing import NDArray

from sfor_cl.methods.base import NoOpStrategy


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

    def before_task(self, context: Any) -> None:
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
        if context.task_index == 0 or callback is None:
            return loss
        return loss + self.weight * callback(self.temperature)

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
