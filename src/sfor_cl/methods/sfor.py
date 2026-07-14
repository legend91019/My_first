from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from sfor_cl.subspaces.projectors import project_right
from sfor_cl.subspaces.statistics import wrp_update


@dataclass(slots=True)
class SforLayerState:
    core: NDArray[np.float32]
    b_after_task_one: NDArray[np.floating] | None = None
    a_before_step: NDArray[np.floating] | None = None

    def project_a_gradient(self, gradient: NDArray[np.floating], projector: NDArray[np.floating]) -> NDArray[np.float32]:
        return project_right(gradient, projector)

    def protect_step(self, raw_a: NDArray[np.floating], projector: NDArray[np.floating]) -> NDArray[np.floating]:
        if self.a_before_step is None:
            raise RuntimeError("capture A immediately before optimizer.step first")
        return wrp_update(self.a_before_step, raw_a, projector)

    def assert_frozen_b(self, current: NDArray[np.floating]) -> None:
        if self.b_after_task_one is None:
            self.b_after_task_one = current.copy()
        elif not np.array_equal(self.b_after_task_one, current):
            raise RuntimeError("SFOR B changed after Task 1")
