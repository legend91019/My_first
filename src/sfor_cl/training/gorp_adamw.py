from typing import Any

from torch.optim import AdamW


class GorpAdamW(AdamW):  # type: ignore[misc]
    def first_moment(self, parameter: Any) -> Any:
        state = self.state.get(parameter)
        if not state or "exp_avg" not in state:
            raise RuntimeError("GORP first moment is unavailable before an Adam update")
        moment = state["exp_avg"]
        if moment.ndim != 2:
            raise RuntimeError("GORP first moment must be a matrix")
        if not moment.isfinite().all():
            raise FloatingPointError("GORP first moment contains non-finite values")
        return moment
