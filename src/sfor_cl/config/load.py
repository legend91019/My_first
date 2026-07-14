from dataclasses import fields, is_dataclass
from typing import Any, TypeVar, get_args, get_origin, get_type_hints

from sfor_cl.config.schema import RootConfig
from sfor_cl.config.validate import ConfigError, validate_config

T = TypeVar("T")


def _convert(value: Any, annotation: Any) -> Any:
    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin is tuple and args:
        subtype = args[0]
        return tuple(_convert(item, subtype) for item in value)
    candidates = [item for item in args if item is not type(None)]
    if origin is not None and len(candidates) == 1:
        return _convert(value, candidates[0])
    if isinstance(annotation, type) and is_dataclass(annotation):
        return _dataclass_from_mapping(annotation, value)
    return value


def _dataclass_from_mapping(cls: type[T], mapping: dict[str, Any]) -> T:
    allowed = {item.name for item in fields(cls)}  # type: ignore[arg-type]
    unknown = sorted(set(mapping) - allowed)
    if unknown:
        raise ConfigError(f"unknown config keys for {cls.__name__}: {unknown}")
    hints = get_type_hints(cls)
    kwargs = {
        key: _convert(value, hints[key])
        for key, value in mapping.items()
        if key in hints
    }
    return cls(**kwargs)


def config_from_mapping(mapping: dict[str, Any]) -> RootConfig:
    config = _dataclass_from_mapping(RootConfig, mapping)
    validate_config(config)
    return config


def register_hydra_configs() -> None:
    try:
        from hydra.core.config_store import ConfigStore
    except ImportError as exc:
        raise RuntimeError("Install the project dependencies to use Hydra") from exc
    ConfigStore.instance().store(name="sfor_config", node=RootConfig)
