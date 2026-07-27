import unittest

import numpy as np
import torch

from sfor_cl.methods.bsr import wrp_tensor
from sfor_cl.subspaces.projectors import null_projector
from sfor_cl.subspaces.statistics import wrp_update


class WrpTest(unittest.TestCase):
    def test_tensor_wrp_rejects_a_non_projector(self) -> None:
        before = torch.zeros(1, 2)
        raw = torch.ones(1, 2)

        with self.assertRaisesRegex(ValueError, "projector"):
            wrp_tensor(before, raw, torch.ones(2, 2))

    def test_wrp_projects_actual_step_residual(self) -> None:
        before = np.array([[1.0, 1.0, 1.0]], dtype=np.float16)
        raw = np.array([[3.0, 5.0, 7.0]], dtype=np.float16)
        core = np.array([[1.0], [0.0], [0.0]], dtype=np.float32)

        safe = wrp_update(before, raw, null_projector(core))

        np.testing.assert_allclose((safe.astype(np.float32) - before) @ core, 0.0)
        self.assertEqual(safe.dtype, before.dtype)

    def test_wrp_is_noop_for_already_safe_residual(self) -> None:
        before = np.zeros((1, 3), dtype=np.float32)
        raw = np.array([[0.0, 2.0, 3.0]], dtype=np.float32)
        core = np.array([[1.0], [0.0], [0.0]], dtype=np.float32)

        safe = wrp_update(before, raw, null_projector(core))

        np.testing.assert_array_equal(safe, raw)


if __name__ == "__main__":
    unittest.main()
