import numpy as np
import torch

from sfor_cl.methods.base_svd import BaseSvdStrategy
from sfor_cl.subspaces.features import HistoricalSubspace
from sfor_cl.training.checkpoint import (
    compact_runtime_state,
    restore_runtime_state,
)


def test_runtime_checkpoint_compacts_historical_projectors_and_restores_them() -> None:
    core = np.eye(8, 2, dtype=np.float32)
    projector = np.eye(8, dtype=np.float32) - core @ core.T
    subspace = HistoricalSubspace(
        core=core,
        wide_core=core,
        projector=projector,
        singular_values=np.ones(8, dtype=np.float32),
        k_layer=2,
        wide_rank=2,
    )
    runtime_state = {
        "historical_subspaces": {"layer": subspace},
        "projectors": {"layer": torch.from_numpy(projector)},
    }

    compacted = compact_runtime_state(runtime_state)

    assert "projectors" not in compacted
    assert compacted["historical_subspaces"]["layer"]["format"] == (
        "historical_subspace_v1"
    )
    assert compacted["historical_subspaces"]["layer"]["projector"] is None

    restored = restore_runtime_state(compacted)

    restored_subspace = restored["historical_subspaces"]["layer"]
    np.testing.assert_allclose(restored_subspace.core, core)
    np.testing.assert_allclose(restored_subspace.projector, projector)
    torch.testing.assert_close(
        restored["projectors"]["layer"], torch.from_numpy(projector)
    )


def test_base_svd_keeps_structured_subspaces_for_checkpointing() -> None:
    core = np.eye(8, 2, dtype=np.float32)
    subspace = HistoricalSubspace(
        core=core,
        wide_core=core,
        projector=np.eye(8, dtype=np.float32) - core @ core.T,
        singular_values=np.ones(8, dtype=np.float32),
        k_layer=2,
        wide_rank=2,
    )

    class Collector:
        def remove_hooks(self) -> None:
            pass

        def subspaces(self, *args: object) -> dict[str, HistoricalSubspace]:
            del args
            return {"layer": subspace}

        def projectors(self, *args: object) -> dict[str, torch.Tensor]:
            del args
            return {"layer": torch.from_numpy(subspace.projector)}

    class Context:
        task_index = 0
        method_data = {"feature_collector": Collector()}

    strategy = BaseSvdStrategy()
    strategy.after_task(Context())

    assert "historical_subspaces" in Context.method_data
