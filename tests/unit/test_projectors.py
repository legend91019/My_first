import unittest

import numpy as np

from sfor_cl.subspaces.projectors import (
    energy_rank,
    null_projector,
    project_right,
)


class ProjectorTest(unittest.TestCase):
    def test_null_projector_is_symmetric_idempotent_and_removes_core(self) -> None:
        core = np.array([[1.0], [1.0], [0.0]], dtype=np.float32)
        projector = null_projector(core)

        np.testing.assert_allclose(projector, projector.T, atol=1e-6)
        np.testing.assert_allclose(projector @ projector, projector, atol=1e-6)
        np.testing.assert_allclose(projector @ core, 0.0, atol=1e-6)

    def test_energy_rank_uses_squared_singular_value_energy_and_clamps(self) -> None:
        values = np.array([3.0, 2.0, 1.0], dtype=np.float32)

        self.assertEqual(energy_rank(values, tau=0.90, k_min=1, max_k=3), 2)
        self.assertEqual(energy_rank(values, tau=0.01, k_min=2, max_k=3), 2)
        self.assertEqual(energy_rank(values, tau=1.00, k_min=1, max_k=2), 2)

    def test_right_projection_removes_historical_component(self) -> None:
        core = np.array([[1.0], [0.0], [0.0]], dtype=np.float32)
        update = np.array([[2.0, 3.0, 4.0]], dtype=np.float32)

        projected = project_right(update, null_projector(core))

        np.testing.assert_allclose(projected @ core, 0.0, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
