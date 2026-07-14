from typing import Any, Protocol


class MethodStrategy(Protocol):
    def on_sequence_start(self, context: Any) -> None: ...
    def before_task(self, context: Any) -> None: ...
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
