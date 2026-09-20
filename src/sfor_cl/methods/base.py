from collections.abc import Iterable
from typing import Any, Protocol

from sfor_cl.training.optimizer import build_adamw


class MethodStrategy(Protocol):
    def on_sequence_start(self, context: Any) -> None: ...
    def before_task(self, context: Any) -> None: ...
    def backward(self, loss: Any, context: Any, divisor: int) -> None: ...
    def build_optimizer(
        self, parameters: Iterable[Any], trainer_config: Any
    ) -> Any: ...
    def augment_loss(self, loss: Any, context: Any) -> Any: ...
    def project_gradients(self, context: Any) -> None: ...
    def before_optimizer_step(self, context: Any) -> None: ...
    def after_optimizer_step(self, context: Any) -> None: ...
    def after_task(self, context: Any) -> None: ...
    def state_dict(self) -> dict[str, Any]: ...
    def load_state_dict(self, state: dict[str, Any]) -> None: ...


class NoOpStrategy:
    def on_sequence_start(self, context: Any) -> None:
        del context

    def before_task(self, context: Any) -> None:
        del context

    def backward(self, loss: Any, context: Any, divisor: int) -> None:
        del context
        (loss / divisor).backward()

    def build_optimizer(self, parameters: Iterable[Any], config: Any) -> Any:
        return build_adamw(parameters, config)

    def augment_loss(self, loss: Any, context: Any) -> Any:
        del context
        return loss

    def project_gradients(self, context: Any) -> None:
        del context

    def before_optimizer_step(self, context: Any) -> None:
        del context

    def after_optimizer_step(self, context: Any) -> None:
        del context

    def after_task(self, context: Any) -> None:
        del context

    def state_dict(self) -> dict[str, Any]:
        return {}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state:
            raise ValueError("NoOpStrategy has no state")
