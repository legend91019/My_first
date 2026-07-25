import unittest
import warnings
from unittest.mock import patch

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

    def test_historical_subspace_svd_uses_float64_once(self) -> None:
        features = np.array(
            [[1.0e20, 1.0, 0.0], [1.0, 1.0e-20, 1.0]], dtype=np.float32
        )
        original_svd = np.linalg.svd
        seen_dtypes: list[np.dtype] = []

        def require_float64(matrix, *args, **kwargs):
            seen_dtypes.append(matrix.dtype)
            if matrix.dtype != np.float64:
                raise np.linalg.LinAlgError("diagnostic SVD requires FP64")
            return original_svd(matrix, *args, **kwargs)

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            with patch("numpy.linalg.svd", side_effect=require_float64) as svd:
                result = adaptive_historical_subspace(
                    features, tau=0.9, k_min=1, max_k=2
                )

        self.assertEqual(seen_dtypes, [np.dtype(np.float64)])
        self.assertEqual(svd.call_count, 1)
        np.testing.assert_allclose(
            result.projector @ result.core, 0.0, atol=1e-5
        )


if __name__ == "__main__":
    unittest.main()
