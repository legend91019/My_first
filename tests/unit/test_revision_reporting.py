import unittest

from sfor_cl.methods.provenance import MAIN_PROVENANCE
from sfor_cl.reporting.revision import (
    MAIN_TABLE_METHODS,
    attach_intransigence,
    main_table_rows,
)


class RevisionReportingTest(unittest.TestCase):
    def test_main_table_covers_all_sixteen_audited_methods(self) -> None:
        self.assertEqual(len(MAIN_TABLE_METHODS), 16)
        self.assertEqual(
            MAIN_TABLE_METHODS,
            (
                "seq_lora",
                "inc_lora",
                "replay_5pct",
                "lwf",
                "ewc",
                "projected_lora",
                "olora",
                "n_lora",
                "sd_lora",
                "inflora",
                "cl_lora",
                "gorp",
                "sfor",
                "mature_sfor",
                "olora_bsr",
                "sd_lora_bsr",
            ),
        )

    def test_main_table_rows_use_approved_order_labels_and_resource_costs(self) -> None:
        rows = []
        for index, method in enumerate(reversed(MAIN_TABLE_METHODS)):
            provenance = MAIN_PROVENANCE[method]
            method_resources = {}
            if method == "gorp":
                method_resources = {
                    "gorp_full_rank_parameters": 1_000,
                    "gorp_low_rank_parameters": 100,
                    "gorp_svd_seconds": 2.5,
                    "gorp_peak_matrix_elements": 4_096,
                }
            elif method == "projected_lora":
                method_resources = {
                    "feature_svd_seconds": 1.5,
                    "feature_svd_peak_matrix_elements": 2_048,
                }
            rows.append(
                {
                    "method": method,
                    "seed": 42,
                    "aa": 0.5 + index / 100,
                    "provenance": {
                        "label": provenance.label,
                        "repository": provenance.repository,
                        "commit": provenance.commit,
                        "adaptation": provenance.adaptation,
                        "omissions": provenance.omissions,
                    },
                    "protocol": {
                        "tasks": [
                            {
                                "wall_time_seconds": 10.0,
                                "peak_allocated_bytes": 2**30,
                                "peak_reserved_bytes": 2 * 2**30,
                                "planned_steps": 250,
                                "executed_steps": 250,
                                "trainable_parameters": 100,
                                "stored_parameters": 200,
                                "training_examples": 2_000,
                                "replay_replacements": 100
                                if method == "replay_5pct"
                                else 0,
                                "fisher_examples": 100 if method == "ewc" else 0,
                                "auxiliary_forwards": 2,
                                "svd_count": 1,
                                "method_resources": method_resources,
                            }
                        ]
                    },
                    "resource_costs": {
                        "hardware": {
                            "gpu_name": "NVIDIA A100-SXM4-80GB",
                            "gpu_count": 1,
                            "gpu_total_bytes": 80 * 2**30,
                            "cuda_visible_devices": "3",
                            "precision": "bf16",
                        },
                        "evaluation": [{"wall_time_seconds": 5.0}],
                    },
                }
            )

        rendered = main_table_rows(rows)

        self.assertEqual(
            tuple(row["method"] for row in rendered), MAIN_TABLE_METHODS
        )
        projected = next(
            row for row in rendered if row["method"] == "projected_lora"
        )
        self.assertEqual(
            projected["method_label"],
            "Projected LoRA (historical Base-SVD)",
        )
        self.assertNotIn("Adaptive SVD", projected["method_label"])
        adapted = {row["method"]: row["adaptation"] for row in rendered}
        self.assertEqual(adapted["sd_lora"], "causal_lm_adaptation")
        self.assertEqual(adapted["inflora"], "causal_lm_adaptation")
        self.assertEqual(adapted["cl_lora"], "causal_lm_adaptation")
        gorp = next(row for row in rendered if row["method"] == "gorp")
        self.assertEqual(gorp["train_wall_time_seconds"], 10.0)
        self.assertEqual(gorp["evaluation_wall_time_seconds"], 5.0)
        self.assertEqual(gorp["total_wall_time_seconds"], 15.0)
        self.assertAlmostEqual(gorp["gpu_hours"], 15.0 / 3600)
        self.assertEqual(gorp["peak_allocated_bytes"], 2**30)
        self.assertEqual(gorp["gorp_full_rank_parameters"], 1_000)
        self.assertEqual(gorp["gorp_svd_seconds"], 2.5)
        self.assertEqual(gorp["gpu_name"], "NVIDIA A100-SXM4-80GB")
        self.assertEqual(projected["svd_seconds"], 1.5)
        self.assertEqual(projected["svd_peak_matrix_elements"], 2_048)
        replay = next(row for row in rendered if row["method"] == "replay_5pct")
        self.assertEqual(replay["replay_replacements"], 100)

    def test_intransigence_joins_exact_single_task_reference(self) -> None:
        runs = [
            {
                "model": "qwen3_4b_base",
                "benchmark": "trace",
                "method": "sfor",
                "seed": 42,
                "acquisition_scores": [0.8, 0.9],
                "bwt": -0.02,
            }
        ]
        references = [
            {
                "model": "qwen3_4b_base",
                "benchmark": "trace",
                "seed": 42,
                "reference_type": "single_task_lora",
                "scores": [0.85, 0.95],
            }
        ]

        result = attach_intransigence(runs, references)

        self.assertAlmostEqual(result[0]["intransigence"], 0.05)
        self.assertAlmostEqual(result[0]["negative_intransigence"], -0.05)

    def test_missing_reference_is_a_hard_error(self) -> None:
        run = {
            "model": "qwen3_4b_base",
            "benchmark": "trace",
            "method": "sfor",
            "seed": 42,
            "acquisition_scores": [0.8],
        }

        with self.assertRaisesRegex(ValueError, "missing single-task reference"):
            attach_intransigence([run], [])


if __name__ == "__main__":
    unittest.main()
