import numpy as np
from numpy.typing import NDArray

from sfor_cl.subspaces.projectors import project_right


def wrp_update(
    before: NDArray[np.floating],
    raw: NDArray[np.floating],
    projector: NDArray[np.floating],
) -> NDArray[np.floating]:
    if before.shape != raw.shape:
        raise ValueError("before and raw parameters must have identical shapes")
    output_dtype = before.dtype
    before_fp32 = np.asarray(before, dtype=np.float32)
    raw_fp32 = np.asarray(raw, dtype=np.float32)
    safe = before_fp32 + project_right(raw_fp32 - before_fp32, projector)
    if not np.isfinite(safe).all():
        raise ValueError("WRP produced NaN or Inf")
    return safe.astype(output_dtype)
