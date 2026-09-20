import unittest
import warnings
from unittest.mock import patch

import numpy as np
import torch

from sfor_cl.subspaces.features import (
    HistoricalFeatureCollector,
    adaptive_historical_subspace,
)


class FeatureSubspaceTest(unittest.TestCase):
    def test_feature_collector_excludes_padding_tokens(self) -> None:
        collector = HistoricalFeatureCollector(sample_budget_per_layer=8)
        collector.set_attention_mask(torch.tensor([[1, 1, 0]]))
        values = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [99.0, 99.0]]])

        collector.capture("layer", values)

        self.assertTrue(
            torch.equal(torch.cat(collector.samples["layer"]), values[0, :2])
        )

    def test_feature_collector_rejects_shape_and_nonfinite_values(self) -> None:
        collector = HistoricalFeatureCollector(sample_budget_per_layer=8)
        collector.set_attention_mask(torch.tensor([[1, 1]]))
        with self.assertRaisesRegex(ValueError, "batch/sequence"):
            collector.capture("layer", torch.ones(1, 3, 2))
        collector.set_attention_mask(torch.tensor([[1, 1]]))
        with self.assertRaisesRegex(ValueError, "NaN or Inf"):
            collector.capture("layer", torch.tensor([[[1.0], [float("nan")]]]))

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

    def test_historical_subspace_exposes_nested_fixed_cap_wide_core(self) -> None:
        features = np.diag(np.arange(80, 0, -1, dtype=np.float32))

        result = adaptive_historical_subspace(
            features,
            tau=0.5,
            k_min=2,
            max_k=20,
            wide_max_k=64,
        )

        self.assertEqual(result.wide_core.shape, (80, 64))
        self.assertEqual(result.wide_rank, 64)
        self.assertLessEqual(result.k_layer, result.wide_rank)
        np.testing.assert_allclose(
            result.core,
            result.wide_core[:, : result.k_layer],
            atol=1e-7,
        )

    def test_collector_projectors_match_structured_subspaces(self) -> None:
        collector = HistoricalFeatureCollector(sample_budget_per_layer=8)
        collector.samples = {
            "layer": [torch.tensor([[3.0, 0.0], [0.0, 1.0]])]
        }

        structured = collector.subspaces(
            tau=0.9,
            k_min=1,
            max_k=2,
            wide_max_k=2,
        )
        projectors = collector.projectors(tau=0.9, k_min=1, max_k=2)

        np.testing.assert_allclose(
            projectors["layer"].numpy(),
            structured["layer"].projector,
            atol=0.0,
        )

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

    def test_projector_build_records_svd_costs_shapes_and_ranks(self) -> None:
        collector = HistoricalFeatureCollector(sample_budget_per_layer=8)
        collector.samples = {
            "layer": [torch.tensor([[3.0, 0.0], [0.0, 1.0]])]
        }

        collector.projectors(tau=0.9, k_min=1, max_k=2)

        diagnostics = collector.last_projector_diagnostics
        self.assertEqual(diagnostics["count"], 1)
        self.assertEqual(diagnostics["shapes"], {"layer": (2, 2)})
        self.assertEqual(diagnostics["ranks"], {"layer": 1})
        self.assertGreater(diagnostics["duration_seconds"], 0.0)
        self.assertEqual(diagnostics["peak_elements"], 4)

    def test_feature_collector_resume_matches_uninterrupted_projector(self) -> None:
        first_task = torch.tensor([[[3.0, 0.0], [0.0, 2.0]]])
        second_task = torch.tensor([[[1.0, 1.0], [0.5, 0.0]]])
        mask = torch.ones(1, 2, dtype=torch.long)
        uninterrupted = HistoricalFeatureCollector(sample_budget_per_layer=8)
        uninterrupted.set_attention_mask(mask)
        uninterrupted.capture("layer", first_task)

        restored = HistoricalFeatureCollector(sample_budget_per_layer=1)
        restored.load_state_dict(uninterrupted.state_dict())
        for collector in (uninterrupted, restored):
            collector.set_attention_mask(mask)
            collector.capture("layer", second_task)

        expected = uninterrupted.projectors(tau=0.9, k_min=1, max_k=2)
        actual = restored.projectors(tau=0.9, k_min=1, max_k=2)

        self.assertEqual(restored.sample_budget, 8)
        torch.testing.assert_close(actual["layer"], expected["layer"])

    def test_feature_collector_rejects_nonfinite_checkpoint_samples(self) -> None:
        collector = HistoricalFeatureCollector(sample_budget_per_layer=8)

        with self.assertRaisesRegex(ValueError, "NaN or Inf"):
            collector.load_state_dict(
                {
                    "sample_budget": 8,
                    "samples": {"layer": [torch.tensor([[float("nan")]])]},
                }
            )


if __name__ == "__main__":
    unittest.main()
