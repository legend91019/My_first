import numpy as np
import pytest

from sfor_cl.subspaces.dual_gpm import (
    DualGpmBank,
    DualGpmLayerState,
    route_dual_gpm,
    update_dual_gpm,
)


def test_dual_gpm_switches_to_retain_representation_above_half_dimension() -> None:
    state = update_dual_gpm(None, np.diag([4.0, 3.0, 2.0, 1.0]), 0.95)

    assert state.mode == "retain"
    assert state.basis.shape[1] <= state.basis.shape[0] // 2


def test_dual_gpm_remove_and_retain_routes_match_official_operators() -> None:
    features = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    basis = np.array([[1.0], [0.0], [0.0]], dtype=np.float32)
    remove = DualGpmLayerState(basis, "remove")
    retain = DualGpmLayerState(basis, "retain")
    projector = basis @ basis.T

    np.testing.assert_allclose(
        route_dual_gpm(remove, features), features - features @ projector
    )
    np.testing.assert_allclose(
        route_dual_gpm(retain, features), features @ projector
    )


def test_dual_gpm_threshold_interpolates_remove_and_retain_updates() -> None:
    features = np.diag([4.0, 3.0, 2.0, 1.0])
    remove = DualGpmLayerState(
        np.array([[1.0], [0.0], [0.0], [0.0]], dtype=np.float32),
        "remove",
    )
    updated_remove = update_dual_gpm(remove, features, threshold=0.75)
    assert updated_remove.mode == "remove"
    np.testing.assert_allclose(
        np.abs(updated_remove.basis), np.eye(4, dtype=np.float32)[:, :2], atol=1e-6
    )

    retain = DualGpmLayerState(
        np.eye(4, dtype=np.float32)[:, 1:],
        "retain",
    )
    updated_retain = update_dual_gpm(retain, features, threshold=0.75)
    assert updated_retain.mode == "retain"
    np.testing.assert_allclose(
        np.abs(updated_retain.basis),
        np.eye(4, dtype=np.float32)[:, 2:],
        atol=1e-6,
    )


def test_dual_gpm_rejects_zero_energy_and_bank_checks_routed_rank() -> None:
    with pytest.raises(ValueError, match="zero energy"):
        update_dual_gpm(None, np.zeros((3, 3)), threshold=0.9)

    bank = DualGpmBank(
        {"layer": DualGpmLayerState(np.eye(3, dtype=np.float32)[:, :1], "retain")}
    )
    with pytest.raises(RuntimeError, match="rank 2"):
        bank.route_current({"layer": np.eye(3)}, rank=2)


def test_dual_gpm_bank_updates_each_layer_and_round_trips() -> None:
    features = {"a": np.diag([3.0, 2.0, 1.0]), "b": np.diag([2.0, 1.0])}
    bank = DualGpmBank()
    bank.update(features, threshold=0.8)
    restored = DualGpmBank.from_state_dict(bank.state_dict())

    assert restored.state_dict().keys() == bank.state_dict().keys()
    for name in features:
        assert restored.states[name].mode == bank.states[name].mode
        np.testing.assert_array_equal(
            restored.states[name].basis, bank.states[name].basis
        )
