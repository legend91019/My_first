import unittest

import numpy as np

from sfor_cl.subspaces.features import adaptive_historical_subspace


class FeatureSubspaceTest(unittest.TestCase):
    def test_historical_features_define_right_singular_core_and_null_projector(
        self,
    ) -> None:
        features = np.array(
            [[3.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 0.1]],
            dtype=np.float32,
        )

        result = adaptive_historical_subspace(features, tau=0.9, k_min=1, max_k=3)

        self.assertEqual(result.k_layer, 2)
        np.testing.assert_allclose(result.projector @ result.core, 0.0, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
