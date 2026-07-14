from collections.abc import Callable

from sfor_cl.methods.base import NoOpStrategy
from sfor_cl.methods.base_svd import BaseSvdStrategy
from sfor_cl.methods.ewc import EwcStrategy
from sfor_cl.methods.olora import OLoraStrategy
from sfor_cl.methods.sd_lora import SdLoraStrategy
from sfor_cl.methods.seqft import SeqFtStrategy


class SforStrategy(NoOpStrategy):
    pass


class MatureSforStrategy(NoOpStrategy):
    pass


METHODS: dict[str, Callable[[], NoOpStrategy]] = {
    "seqft": SeqFtStrategy,
    "ewc": EwcStrategy,
    "base_svd": BaseSvdStrategy,
    "olora": OLoraStrategy,
    "sfor": SforStrategy,
    "mature_sfor": MatureSforStrategy,
    "sd_lora": SdLoraStrategy,
}


def create_method(name: str) -> NoOpStrategy:
    try:
        return METHODS[name]()
    except KeyError as exc:
        raise KeyError(f"unknown method {name!r}; choose from {sorted(METHODS)}") from exc
