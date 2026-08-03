import copy
import unittest

from sfor_cl.methods.provenance import MAIN_PROVENANCE
from sfor_cl.reporting import revision as revision_reporting
from sfor_cl.reporting.revision import (
    MAIN_TABLE_METHODS,
    aggregate_main_group,
    aggregate_main_table,
    attach_intransigence,
    main_table_rows,
)


class RevisionReportingTest(unittest.TestCase):
    @staticmethod
    def _complete_main_cells() -> list[dict[str, object]]:
        provenance = MAIN_PROVENANCE["seq_lora"]
        rows: list[dict[str, object]] = []
        for order_index, order in enumerate(("order_1", "order_2", "order_3")):
            for seed_index, seed in enumerate((42, 2026, 38)):
                base = 0.5 + order_index * 0.1 + seed_index * 0.01
                rows.append(
                    {
                        "status": "complete",
                        "run_id": f"seq-{order}-{seed}",
                        "model": "qwen3_4b_base",
                        "experiment": "revision/main",
                        "variant": "main_outcomes",
                        "benchmark": "official_cl_benchmark_v3",
                        "method": "seq_lora",
                        "order": order,
                        "seed": seed,
                        "protocol_hash": "official_cl_benchmark_v3",
                        "asset_manifest_hash": "a" * 64,
                        "selection_lock_hash": "b" * 64,
                        "deployment_commit": "c" * 40,
                        "deployment_tree": "d" * 40,
                        "deployment_archive_sha256": "e" * 64,
                        "aa": base,
                        "la": base + 0.02,
                        "bwt": -base / 10,
                        "fm": base / 10,
                        "invalid_count": seed_index,
                        "invalid_rate": seed_index / 30_400,
                        "task_score_matrix": [
                            [base, None, None, None],
                            [base, base, None, None],
                            [base, base, base, None],
                            [base, base, base, base],
                        ],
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
                                    "planned_steps": 100,
                                    "executed_steps": 100,
                                    "trainable_parameters": 100,
                                    "stored_parameters": 100 * (task + 1),
                                    "training_examples": (10_000, 5_000, 10_000, 4_000)[
                                        task
                                    ],
                                    "replay_replacements": 0,
                                    "fisher_examples": 0,
                                    "auxiliary_forwards": 0,
                                    "svd_count": 0,
                                    "method_resources": {},
                                }
                                for task in range(4)
                            ]
                        },
                        "resource_costs": {
                            "hardware": {
                                "gpu_name": "NVIDIA A100-SXM4-80GB",
                                "gpu_count": 1,
                                "gpu_total_bytes": 80 * 2**30,
                                "cuda_visible_devices": "0",
                                "precision": "bf16",
                            },
                            "evaluation": [{"wall_time_seconds": 20.0}],
                        },
                    }
                )
        return rows

    def test_main_table_aggregates_three_seeds_inside_each_order(self) -> None:
        aggregate = getattr(revision_reporting, "aggregate_main_group", None)
        self.assertIsNotNone(aggregate)

        result = aggregate(self._complete_main_cells())

        self.assertEqual(len(result), 1)
        row = result[0]
        self.assertAlmostEqual(row["orders"]["order_1"]["aa"]["mean"], 0.51)
        self.assertAlmostEqual(row["orders"]["order_1"]["aa"]["std"], 0.01)
        self.assertAlmostEqual(row["orders"]["order_2"]["aa"]["mean"], 0.61)
        self.assertAlmostEqual(row["orders"]["order_3"]["aa"]["mean"], 0.71)
        self.assertAlmostEqual(row["avg"]["aa"], 0.61)
        self.assertEqual(row["orders"]["order_1"]["n"], 3)
        self.assertEqual(len(row["cells"]), 9)

    def test_main_table_rejects_incomplete_duplicate_or_mixed_cells(self) -> None:
        aggregate = getattr(revision_reporting, "aggregate_main_group", None)
        self.assertIsNotNone(aggregate)
        rows = self._complete_main_cells()

        with self.assertRaisesRegex(ValueError, "seed"):
            aggregate(rows[:-1])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            aggregate([*rows, copy.deepcopy(rows[0])])
        mixed = copy.deepcopy(rows)
        mixed[-1]["asset_manifest_hash"] = "b" * 64
        with self.assertRaisesRegex(ValueError, "contract"):
            aggregate(mixed)

    def test_main_table_rejects_nonfinite_matrix_and_resource_gaps(self) -> None:
        aggregate = getattr(revision_reporting, "aggregate_main_group", None)
        self.assertIsNotNone(aggregate)
        rows = self._complete_main_cells()

        nonfinite = copy.deepcopy(rows)
        nonfinite[0]["aa"] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite"):
            aggregate(nonfinite)
        matrix = copy.deepcopy(rows)
        matrix[0]["task_score_matrix"][3][0] = None
        with self.assertRaisesRegex(ValueError, "matrix"):
            aggregate(matrix)
        resources = copy.deepcopy(rows)
        del resources[0]["protocol"]["tasks"][0]["executed_steps"]
        with self.assertRaisesRegex(ValueError, "resource"):
            aggregate(resources)

    def test_full_main_table_requires_exact_288_cell_grid(self) -> None:
        with self.assertRaisesRegex(ValueError, "288"):
            aggregate_main_table(self._complete_main_cells())

        rows = []
        for model in ("qwen3_4b_base", "qwen3_8b_base"):
            for method in MAIN_TABLE_METHODS:
                provenance = MAIN_PROVENANCE[method]
                for source in self._complete_main_cells():
                    row = copy.deepcopy(source)
                    row["run_id"] = (
                        f"{model}-{method}-{row['order']}-{row['seed']}"
                    )
                    row["model"] = model
                    row["method"] = method
                    row["provenance"] = {
                        "label": provenance.label,
                        "repository": provenance.repository,
                        "commit": provenance.commit,
                        "adaptation": provenance.adaptation,
                        "omissions": provenance.omissions,
                    }
                    rows.append(row)

        result = aggregate_main_table(rows)

        self.assertEqual(len(rows), 288)
        self.assertEqual(len(result), 32)

    def test_main_group_rejects_non_main_and_mixed_deployment_cells(self) -> None:
        smoke = self._complete_main_cells()
        smoke[0]["variant"] = "anchor_gate"
        with self.assertRaisesRegex(ValueError, "main_outcomes"):
            aggregate_main_group(smoke)

        mixed = self._complete_main_cells()
        mixed[-1]["selection_lock_hash"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "identity"):
            aggregate_main_group(mixed)

        mixed = self._complete_main_cells()
        mixed[-1]["deployment_tree"] = "f" * 40
        with self.assertRaisesRegex(ValueError, "identity"):
            aggregate_main_group(mixed)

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
