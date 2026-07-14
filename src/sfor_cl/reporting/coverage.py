from collections.abc import Iterable

from sfor_cl.runtime.experiments import ExperimentCell


def require_cells(
    expected: tuple[ExperimentCell, ...], observed_ids: Iterable[str]
) -> None:
    observed = set(observed_ids)
    missing = sorted(cell.cell_id for cell in expected if cell.cell_id not in observed)
    if missing:
        preview = ", ".join(missing[:10])
        suffix = "..." if len(missing) > 10 else ""
        raise ValueError(f"missing {len(missing)} report cells: {preview}{suffix}")
