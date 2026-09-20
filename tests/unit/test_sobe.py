import unittest

import numpy as np

from sfor_cl.methods.mature_sfor import (
    MatureSforStrategy,
    expand_lora_pair,
    historical_b_gradient_mask,
    rank_trajectory,
)


class SobeTest(unittest.TestCase):
    def test_expansion_preserves_forward_map_and_orthogonalizes_new_b(self) -> None:
        rng = np.random.default_rng(7)
        a = rng.normal(size=(8, 6)).astype(np.float32)
        b, _ = np.linalg.qr(rng.normal(size=(16, 8)).astype(np.float32))
        before = b @ a

        expanded = expand_lora_pair(a, b, requested_delta=2, max_rank=13, seed=9)

        np.testing.assert_allclose(expanded.b @ expanded.a, before, atol=1e-6)
        np.testing.assert_allclose(expanded.b[:, :8], b, atol=0.0)
        np.testing.assert_allclose(b.T @ expanded.b[:, 8:], 0.0, atol=1e-5)
        self.assertEqual(expanded.event.actual_delta, 2)

    def test_growth_is_capped_and_records_actual_delta(self) -> None:
        rng = np.random.default_rng(3)
        a = rng.normal(size=(12, 4)).astype(np.float32)
        b, _ = np.linalg.qr(rng.normal(size=(16, 12)).astype(np.float32))

        expanded = expand_lora_pair(a, b, requested_delta=2, max_rank=13, seed=4)

        self.assertEqual(expanded.event.rank_before, 12)
        self.assertEqual(expanded.event.requested_delta, 2)
        self.assertEqual(expanded.event.actual_delta, 1)
        self.assertEqual(expanded.event.rank_after, 13)

    def test_old_b_columns_are_masked_and_new_columns_train(self) -> None:
        gradient = np.ones((4, 5), dtype=np.float32)

        masked = historical_b_gradient_mask(gradient, historical_rank=3)

        np.testing.assert_array_equal(masked[:, :3], 0.0)
        np.testing.assert_array_equal(masked[:, 3:], 1.0)

    def test_model_specific_five_task_trajectories(self) -> None:
        self.assertEqual(rank_trajectory(8, 1, 13, transitions=4), (8, 9, 10, 11, 12))
        self.assertEqual(rank_trajectory(8, 2, 13, transitions=4), (8, 10, 12, 13, 13))

    def test_mature_sfor_resume_restores_growth_configuration_and_events(self) -> None:
        strategy = MatureSforStrategy(max_rank=17, expansion_step=2, tau=0.95)
        strategy.rank_events = [
            {
                "layer": "block.q_proj",
                "rank_before": 8,
                "requested_delta": 2,
                "actual_delta": 2,
                "rank_after": 10,
                "max_rank": 17,
            }
        ]
        restored = MatureSforStrategy()

        restored.load_state_dict(strategy.state_dict())

        self.assertEqual(restored.max_rank, 17)
        self.assertEqual(restored.expansion_step, 2)
        self.assertEqual(restored.rank_events, strategy.rank_events)
        self.assertEqual(restored.tau, 0.95)


if __name__ == "__main__":
    unittest.main()
