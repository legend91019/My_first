import pytest
import torch

from sfor_cl.probes.trace import (
    aggregate_layer_traces,
    capture_factor_anchor,
    measure_layer_trace,
)


def test_shared_layer_trace_matches_dense_effective_update() -> None:
    anchor_a = torch.tensor([[1.0, 2.0], [0.0, 1.0]])
    anchor_b = torch.tensor([[1.0, 0.0], [0.0, 2.0]])
    current_a = torch.tensor([[2.0, 2.0], [0.0, 2.0]])
    current_b = torch.tensor([[1.0, 1.0], [0.0, 2.0]])
    basis = torch.tensor([[1.0], [0.0]])
    anchor = capture_factor_anchor(anchor_a, anchor_b, scaling=2.0)

    trace = measure_layer_trace(
        "layer.q_proj",
        current_a,
        current_b,
        scaling=2.0,
        anchor=anchor,
        old_basis=basis,
    )

    dense = 2.0 * (current_b @ current_a - anchor_b @ anchor_a)
    assert trace.effective_drift_norm == pytest.approx(dense.norm().item())
    assert trace.old_subspace_drift_norm == pytest.approx(
        (dense @ basis).norm().item()
    )
    assert trace.old_subspace_ratio == pytest.approx(
        (dense @ basis).norm().item() / dense.norm().item()
    )
    assert trace.a_drift_norm == pytest.approx((current_a - anchor_a).norm().item())
    assert trace.b_drift_norm == pytest.approx((current_b - anchor_b).norm().item())
    assert trace.new_block_effective_norm == 0.0


def test_expanded_layer_separates_history_drift_and_new_block_growth() -> None:
    anchor_a = torch.tensor([[1.0, 0.0]])
    anchor_b = torch.tensor([[1.0], [0.0]])
    current_a = torch.tensor([[1.0, 1.0], [2.0, 0.0]])
    current_b = torch.tensor([[1.0, 3.0], [1.0, 0.0]])
    basis = torch.eye(2)
    anchor = capture_factor_anchor(anchor_a, anchor_b, scaling=1.0)

    trace = measure_layer_trace(
        "layer.v_proj",
        current_a,
        current_b,
        scaling=1.0,
        anchor=anchor,
        old_basis=basis,
    )

    dense = current_b @ current_a - anchor_b @ anchor_a
    new_dense = current_b[:, 1:] @ current_a[1:]
    assert trace.historical_rank == 1
    assert trace.current_rank == 2
    assert trace.a_drift_norm == pytest.approx(1.0)
    assert trace.b_drift_norm == pytest.approx(1.0)
    assert trace.effective_drift_norm == pytest.approx(dense.norm().item())
    assert trace.new_block_effective_norm == pytest.approx(new_dense.norm().item())
    assert trace.old_subspace_ratio == pytest.approx(1.0)


def test_layer_aggregation_uses_energy_sums_not_mean_layer_ratios() -> None:
    anchor = capture_factor_anchor(
        torch.tensor([[1.0, 0.0]]), torch.tensor([[1.0], [0.0]]), 1.0
    )
    first = measure_layer_trace(
        "first",
        torch.tensor([[2.0, 0.0]]),
        torch.tensor([[1.0], [0.0]]),
        1.0,
        anchor,
        torch.tensor([[1.0], [0.0]]),
    )
    second = measure_layer_trace(
        "second",
        torch.tensor([[1.0, 10.0]]),
        torch.tensor([[1.0], [0.0]]),
        1.0,
        anchor,
        torch.tensor([[1.0], [0.0]]),
    )

    aggregate = aggregate_layer_traces([first, second])

    assert aggregate["effective_drift_norm"] == pytest.approx(101.0**0.5)
    assert aggregate["old_subspace_drift_norm"] == pytest.approx(1.0)
    assert aggregate["old_subspace_ratio"] == pytest.approx(1.0 / 101.0**0.5)


def test_trace_rejects_rank_shrink_and_nonfinite_factors() -> None:
    anchor = capture_factor_anchor(torch.eye(2), torch.eye(2), 1.0)
    with pytest.raises(ValueError, match="rank cannot shrink"):
        measure_layer_trace(
            "layer",
            torch.ones(1, 2),
            torch.ones(2, 1),
            1.0,
            anchor,
            torch.eye(2),
        )
    with pytest.raises(FloatingPointError, match="finite"):
        capture_factor_anchor(
            torch.tensor([[float("nan"), 0.0]]), torch.ones(2, 1), 1.0
        )
