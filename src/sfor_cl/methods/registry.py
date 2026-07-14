from collections.abc import Callable
from typing import Any

from sfor_cl.methods.base_svd import BaseSvdStrategy
from sfor_cl.methods.ewc import EwcStrategy
from sfor_cl.methods.mature_sfor import MatureSforStrategy
from sfor_cl.methods.olora import OLoraStrategy
from sfor_cl.methods.sd_lora import SdLoraStrategy
from sfor_cl.methods.seqft import SeqFtStrategy
from sfor_cl.methods.sfor import SforStrategy

METHODS: dict[str, Callable[[], object]] = {
    "seqft": SeqFtStrategy,
    "ewc": EwcStrategy,
    "base_svd": BaseSvdStrategy,
    "olora": OLoraStrategy,
    "sfor": SforStrategy,
    "mature_sfor": MatureSforStrategy,
    "sd_lora": SdLoraStrategy,
}


def create_method(name: str, config: Any | None = None) -> Any:
    if config is not None:
        if name == "sfor":
            return SforStrategy(
                wrp=config.wrp,
                tau=config.tau,
                k_min=config.k_min,
                max_k=config.max_k,
                freeze_b=config.freeze_b,
            )
        if name == "mature_sfor":
            return MatureSforStrategy(
                max_rank=config.max_rank,
                expansion_step=config.expansion_step,
                wrp=config.wrp,
                tau=config.tau,
                k_min=config.k_min,
                max_k=config.max_k,
            )
        if name == "ewc":
            return EwcStrategy()
        if name == "olora":
            return OLoraStrategy(weight=config.orthogonality_weight)
    try:
        return METHODS[name]()
    except KeyError as exc:
        raise KeyError(
            f"unknown method {name!r}; choose from {sorted(METHODS)}"
        ) from exc
