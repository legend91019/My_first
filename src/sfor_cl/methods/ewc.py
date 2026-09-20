from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from sfor_cl.methods.base import NoOpStrategy


@dataclass(slots=True)
class EwcState:
    means: dict[str, NDArray[np.float32]] = field(default_factory=dict)
    fisher: dict[str, NDArray[np.float32]] = field(default_factory=dict)
    sample_count: int = 0

    def penalty(self, parameters: dict[str, NDArray[np.floating]]) -> float:
        total = 0.0
        for name, mean in self.means.items():
            difference = np.asarray(parameters[name], dtype=np.float32) - mean
            total += float(np.sum(self.fisher[name] * np.square(difference)))
        return total


class EwcStrategy(NoOpStrategy):
    def __init__(self, weight: float = 1000.0) -> None:
        self.weight = weight
        self.states: list[EwcState] = []

    def torch_penalty(self, named_parameters: dict[str, Any]) -> Any:
        total: Any = 0.0
        for state in self.states:
            for name, mean in state.means.items():
                parameter = named_parameters[name]
                fisher = parameter.new_tensor(state.fisher[name])
                reference = parameter.new_tensor(mean)
                total = total + (fisher * (parameter - reference).square()).sum()
        return total * (self.weight / 2.0)

    def augment_loss(self, loss: Any, context: Any) -> Any:
        if context.task_index == 0 or not self.states:
            return loss
        parameters = {
            name: parameter
            for name, parameter in context.model.named_parameters()
            if parameter.requires_grad
        }
        return loss + self.torch_penalty(parameters)

    def after_task(self, context: Any) -> None:
        estimator = context.method_data.get("fisher_estimator")
        if estimator is None:
            raise RuntimeError(
                "EWC requires a Fisher estimator from the training runner"
            )
        self.states.append(estimator(context.task_name))

    def state_dict(self) -> dict[str, Any]:
        return {
            "weight": self.weight,
            "states": [
                {
                    "means": state.means,
                    "fisher": state.fisher,
                    "sample_count": state.sample_count,
                }
                for state in self.states
            ],
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.weight = float(state["weight"])
        if "states" in state:
            self.states = [
                EwcState(
                    dict(item["means"]),
                    dict(item["fisher"]),
                    int(item.get("sample_count", 0)),
                )
                for item in state["states"]
            ]
        else:
            self.states = [
                EwcState(
                    dict(state["means"]),
                    dict(state["fisher"]),
                    int(state.get("sample_count", 0)),
                )
            ]
