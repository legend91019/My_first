import os
from pathlib import Path
from typing import Any, cast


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
