from typing import Any

from sfor_cl.methods.mature_sfor import historical_b_gradient_mask
from sfor_cl.methods.olora import OLoraStrategy


class SdLoraStrategy(OLoraStrategy):
    weight = 0.0

    def augment_loss(self, loss: Any, context: Any) -> Any:
        del context
        return loss

    mask_b_gradient = staticmethod(historical_b_gradient_mask)
