from sfor_cl.methods.base import NoOpStrategy
from sfor_cl.methods.mature_sfor import historical_b_gradient_mask


class SdLoraStrategy(NoOpStrategy):
    mask_b_gradient = staticmethod(historical_b_gradient_mask)
