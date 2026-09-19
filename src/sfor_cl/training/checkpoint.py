import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np

from sfor_cl.models.adapters import iter_peft_lora_handles
from sfor_cl.runtime.manifest import RunStore, StageRecord
from sfor_cl.subspaces.features import HistoricalSubspace


@dataclass(frozen=True, slots=True)
class ResumeState:
    next_task_index: int
    sequence_optimizer_step: int
    score_matrix: Any
    protocol_audit: dict[str, Any]
    runtime_state: dict[str, Any]


def compact_runtime_state(runtime_state: dict[str, Any] | None) -> dict[str, Any]:
    """Remove dense historical projectors before serializing a stage.

    A projector for a Mistral attention input is a 4096x4096 float32 matrix.
    The orthonormal historical core is sufficient to reconstruct it after
    loading and is several orders of magnitude smaller.
    """
    compacted = dict(runtime_state or {})
    raw_subspaces = compacted.get("historical_subspaces")
    if not isinstance(raw_subspaces, dict):
        return compacted

    converted: dict[str, dict[str, Any]] = {}
    for name, subspace in raw_subspaces.items():
        if not isinstance(subspace, HistoricalSubspace):
            return compacted
        converted[name] = {
            "format": "historical_subspace_v1",
            "core": np.asarray(subspace.core, dtype=np.float32),
            "wide_core": np.asarray(subspace.wide_core, dtype=np.float32),
            "singular_values": np.asarray(
                subspace.singular_values, dtype=np.float32
            ),
            "k_layer": int(subspace.k_layer),
            "wide_rank": int(subspace.wide_rank),
            "projector": None,
        }
    compacted["historical_subspaces"] = converted
    compacted.pop("projectors", None)
    return compacted


def restore_runtime_state(runtime_state: dict[str, Any] | None) -> dict[str, Any]:
    """Restore compact historical subspaces and their in-memory projectors."""
    restored = dict(runtime_state or {})
    raw_subspaces = restored.get("historical_subspaces")
    if not isinstance(raw_subspaces, dict):
        return restored

    subspaces: dict[str, HistoricalSubspace] = {}
    for name, value in raw_subspaces.items():
        if not isinstance(value, dict) or value.get("format") != (
            "historical_subspace_v1"
        ):
            return restored
        core = np.asarray(value["core"], dtype=np.float32)
        wide_core = np.asarray(value["wide_core"], dtype=np.float32)
        projector = np.eye(core.shape[0], dtype=np.float32) - core @ core.T
        subspaces[name] = HistoricalSubspace(
            core=core,
            wide_core=wide_core,
            projector=projector,
            singular_values=np.asarray(
                value["singular_values"], dtype=np.float32
            ),
            k_layer=int(value["k_layer"]),
            wide_rank=int(value["wide_rank"]),
        )
    restored["historical_subspaces"] = subspaces
    if "projectors" not in restored:
        import torch

        restored["projectors"] = {
            name: torch.from_numpy(subspace.projector)
            for name, subspace in subspaces.items()
        }
    return restored


def save_torch_checkpoint(path: Path, state: dict[str, Any]) -> None:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for checkpoint serialization") from exc
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def load_torch_checkpoint(path: Path, map_location: str = "cpu") -> dict[str, Any]:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for checkpoint serialization") from exc
    return cast(
        dict[str, Any],
        torch.load(path, map_location=map_location, weights_only=False),
    )


def build_stage_checkpoint(
    model: Any,
    strategy: Any,
    *,
    sequence_optimizer_step: int,
    score_matrix: Any,
    protocol_audit: dict[str, Any],
    optimizer_state: dict[str, Any] | None = None,
    scheduler_state: dict[str, Any] | None = None,
    runtime_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    adapters: dict[str, dict[str, Any]] = {}
    base_weights: dict[str, dict[str, Any]] = {}
    for handle in iter_peft_lora_handles(model):
        adapters[handle.name] = {
            "a": handle.a.detach().cpu().clone(),
            "b": handle.b.detach().cpu().clone(),
            "scaling": float(handle.layer.scaling[handle.adapter_name]),
            "a_requires_grad": handle.a.requires_grad,
            "b_requires_grad": handle.b.requires_grad,
        }
        if getattr(strategy, "adaptation", "") == "full_and_lora":
            base_weights[handle.name] = {
                "weight": handle.base_weight.detach().cpu().clone(),
                "requires_grad": handle.base_weight.requires_grad,
            }
    return {
        "adapters": adapters,
        "base_weights": base_weights,
        "method": strategy.state_dict(),
        "rng": _rng_state(),
        "sequence_optimizer_step": sequence_optimizer_step,
        "score_matrix": np.asarray(score_matrix).copy(),
        "protocol_audit": protocol_audit,
        "optimizer": dict(optimizer_state or {}),
        "scheduler": dict(scheduler_state or {}),
        "runtime_state": compact_runtime_state(runtime_state),
    }


def load_latest_stage(model: Any, strategy: Any, store: RunStore) -> ResumeState:
    stages = store.completed_stages()
    if not stages:
        return ResumeState(0, 0, None, {}, {})
    return load_stage(model, strategy, stages[-1])


def load_stage(model: Any, strategy: Any, stage: StageRecord) -> ResumeState:
    state = load_torch_checkpoint(stage.path / "training_state.pt")
    method_state = cast(dict[str, Any], state["method"])
    prepare = getattr(strategy, "prepare_model_for_resume", None)
    if prepare is not None:
        prepare(model, method_state)
    _restore_adapters(model, cast(dict[str, dict[str, Any]], state["adapters"]))
    _restore_base_weights(
        model, cast(dict[str, dict[str, Any]], state.get("base_weights", {}))
    )
    strategy.load_state_dict(method_state)
    _restore_rng(cast(dict[str, Any], state["rng"]))
    return ResumeState(
        stage.stage_index + 1,
        int(state["sequence_optimizer_step"]),
        state.get("score_matrix"),
        cast(dict[str, Any], state.get("protocol_audit", {})),
        restore_runtime_state(cast(dict[str, Any], state.get("runtime_state", {}))),
    )


def _restore_adapters(model: Any, saved: dict[str, dict[str, Any]]) -> None:
    handles = {handle.name: handle for handle in iter_peft_lora_handles(model)}
    if handles.keys() != saved.keys():
        raise RuntimeError("checkpoint adapter layers differ from reconstructed model")
    for name, values in saved.items():
        handle = handles[name]
        a = values["a"]
        b = values["b"]
        if handle.a.shape != a.shape or handle.b.shape != b.shape:
            handle.replace_rank(a, b)
        with __import__("torch").no_grad():
            handle.a.copy_(a.to(handle.a.device, handle.a.dtype))
            handle.b.copy_(b.to(handle.b.device, handle.b.dtype))
        handle.a.requires_grad_(bool(values["a_requires_grad"]))
        handle.b.requires_grad_(bool(values["b_requires_grad"]))
        handle.layer.scaling[handle.adapter_name] = float(values["scaling"])


def _restore_base_weights(model: Any, saved: dict[str, dict[str, Any]]) -> None:
    handles = {handle.name: handle for handle in iter_peft_lora_handles(model)}
    if not set(saved).issubset(handles):
        raise RuntimeError("checkpoint base layers differ from reconstructed model")
    torch = __import__("torch")
    for name, values in saved.items():
        weight = handles[name].base_weight
        source = values["weight"]
        if weight.shape != source.shape:
            raise RuntimeError(f"checkpoint base weight shape differs for {name}")
        with torch.no_grad():
            weight.copy_(source.to(weight.device, weight.dtype))
        weight.requires_grad_(bool(values["requires_grad"]))


def _rng_state() -> dict[str, Any]:
    torch = __import__("torch")
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else (),
    }


def _restore_rng(state: dict[str, Any]) -> None:
    torch = __import__("torch")
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and state.get("cuda"):
        torch.cuda.set_rng_state_all(state["cuda"])
