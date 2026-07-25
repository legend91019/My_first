from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray


def update_observables(
    *,
    a: NDArray[np.floating],
    b: NDArray[np.floating],
    previous_a: NDArray[np.floating],
    inputs: NDArray[np.floating],
    previous_b: NDArray[np.floating] | None = None,
) -> dict[str, float]:
    current_a = np.asarray(a, dtype=np.float64)
    current_b = np.asarray(b, dtype=np.float64)
    old_a = np.asarray(previous_a, dtype=np.float64)
    old_b = (
        current_b if previous_b is None else np.asarray(previous_b, dtype=np.float64)
    )
    features = np.asarray(inputs, dtype=np.float64)
    if current_a.shape != old_a.shape:
        raise ValueError("current and previous A must share a shape")
    if current_b.ndim != 2 or current_a.ndim != 2:
        raise ValueError("LoRA factors must be matrices")
    if current_b.shape[1] != current_a.shape[0]:
        raise ValueError("B and A inner dimensions must match")
    if old_b.shape != current_b.shape or features.shape[-1] != current_a.shape[1]:
        raise ValueError("previous B or probe input shape is incompatible")
    update = current_b @ current_a
    previous_update = old_b @ old_a
    delta_update = update - previous_update
    perturbation = features @ delta_update.T
    return {
        "a_norm": float(np.linalg.norm(current_a)),
        "b_norm": float(np.linalg.norm(current_b)),
        "ba_norm": float(np.linalg.norm(update)),
        "delta_ba_norm": float(np.linalg.norm(delta_update)),
        "output_perturbation_norm": float(np.linalg.norm(perturbation)),
    }


class ProbeRecorder:
    SCHEMA_VERSION = 1

    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    def record(self, **values: Any) -> None:
        row = {"schema_version": self.SCHEMA_VERSION, **values}
        self.rows.append(row)

    def write(self, path: Path) -> None:
        try:
            import pandas as pd
        except ImportError as exc:
            raise RuntimeError(
                "pandas and PyArrow are required to write probes"
            ) from exc
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(self.rows).to_parquet(path, index=False)
