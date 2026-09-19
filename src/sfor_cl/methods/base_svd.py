from typing import Any

from sfor_cl.methods.sfor import SforStrategy


class BaseSvdStrategy(SforStrategy):
    protects_b = False
    applies_wrp = False

    def __init__(self, feature_source: str = "historical") -> None:
        if feature_source != "historical":
            raise ValueError("Base SVD projector must use historical task features")
        super().__init__(wrp=False)
        self.feature_source = feature_source

    def before_task(self, context: Any) -> None:
        handles = self._handles(context)
        collector = context.method_data.get("feature_collector")
        if collector is not None:
            collector.attach(handles)
        for handle in handles:
            handle.set_trainable(True, True)

    def after_task(self, context: Any) -> None:
        method_data = context.method_data
        collector = method_data.get("feature_collector")
        if collector is not None:
            collector.remove_hooks()
            wide_max_k = method_data.get("historical_wide_max_k")
            if wide_max_k is None:
                import torch

                subspaces = collector.subspaces(
                    self.tau, self.k_min, self.max_k
                )
                method_data["historical_subspaces"] = subspaces
                method_data["historical_subspaces_task_index"] = context.task_index
                method_data["projectors"] = {
                    name: torch.from_numpy(value.projector)
                    for name, value in subspaces.items()
                }
            else:
                import torch

                subspaces = collector.subspaces(
                    self.tau,
                    self.k_min,
                    self.max_k,
                    int(wide_max_k),
                )
                method_data["historical_subspaces"] = subspaces
                method_data["historical_subspaces_task_index"] = context.task_index
                method_data["projectors"] = {
                    name: torch.from_numpy(value.projector)
                    for name, value in subspaces.items()
                }
