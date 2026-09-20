import json
import tempfile
import unittest
from pathlib import Path

from sfor_cl.reporting.aggregate import AggregationError, aggregate_three_seeds
from sfor_cl.reporting.load import load_runs
from sfor_cl.reporting.revision import load_revision_runs


class ReportingTest(unittest.TestCase):
    def test_three_seed_mean_and_sample_standard_deviation(self) -> None:
        rows = [
            {"method": "sfor", "seed": 42, "aa": 1.0},
            {"method": "sfor", "seed": 2026, "aa": 2.0},
            {"method": "sfor", "seed": 38, "aa": 3.0},
        ]

        aggregate = aggregate_three_seeds(rows, group_by=("method",), value="aa")

        self.assertEqual(
            aggregate, ({"method": "sfor", "aa_mean": 2.0, "aa_std": 1.0, "n": 3},)
        )

    def test_missing_seed_is_a_hard_error(self) -> None:
        rows = [
            {"method": "sfor", "seed": 42, "aa": 1.0},
            {"method": "sfor", "seed": 38, "aa": 3.0},
        ]

        with self.assertRaisesRegex(AggregationError, "2026"):
            aggregate_three_seeds(rows, group_by=("method",), value="aa")

    def test_run_loader_flattens_config_axes_for_plotting(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "run"
            (run / "metrics").mkdir(parents=True)
            (run / "manifest.json").write_text(
                json.dumps(
                    {
                        "status": "complete",
                        "provenance": {
                            "label": "SFOR (Projected LoRA + BSR)",
                            "commit": "v2",
                            "adaptation": "exact_or_protocol",
                        },
                        "protocol": {"method": "sfor", "tasks": []},
                        "resource_costs": {
                            "hardware": {"gpu_name": "A100", "gpu_count": 1}
                        },
                    }
                ),
                encoding="utf-8",
            )
            (run / "resolved_config.yaml").write_text(
                json.dumps(
                    {
                        "seed": 42,
                        "model": {"alias": "llama2_7b_hf"},
                        "method": {"name": "sfor", "rank": 8, "max_k": 20},
                        "benchmark": {"name": "trace", "order": "order_1"},
                        "trainer": {"epochs": 1},
                        "experiment": {
                            "variant": "k_20",
                            "protocol_hash": "trace-v1",
                            "asset_manifest_hash": "a" * 64,
                        },
                    }
                ),
                encoding="utf-8",
            )
            (run / "metrics" / "summary.json").write_text(
                json.dumps({"aa": 0.5, "bwt": 0.1}), encoding="utf-8"
            )

            row = load_runs(Path(directory))[0]

            self.assertEqual(row["model"], "llama2_7b_hf")
            self.assertEqual(row["method"], "sfor")
            self.assertEqual(row["order"], "order_1")
            self.assertEqual(row["k_layer"], 20)
            self.assertEqual(row["provenance"]["commit"], "v2")
            self.assertEqual(row["protocol"]["method"], "sfor")
            self.assertEqual(row["resource_costs"]["hardware"]["gpu_name"], "A100")
            self.assertEqual(row["status"], "complete")
            self.assertEqual(row["protocol_hash"], "trace-v1")
            self.assertEqual(row["asset_manifest_hash"], "a" * 64)

    def test_revision_loader_adds_matrix_la_and_invalid_output_totals(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "run"
            (run / "metrics").mkdir(parents=True)
            (run / "manifest.json").write_text(
                json.dumps(
                    {
                        "status": "complete",
                        "label_audit": {
                            "stage_01": {
                                "dbpedia": {"failures": 1, "rows": 10}
                            },
                            "stage_02": {
                                "dbpedia": {"failures": 2, "rows": 20}
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )
            (run / "resolved_config.yaml").write_text(
                json.dumps(
                    {
                        "seed": 42,
                        "model": {"alias": "qwen3_4b_base"},
                        "method": {"name": "seq_lora", "rank": 8, "max_k": 20},
                        "benchmark": {
                            "name": "official_cl_benchmark_v3",
                            "order": "order_1",
                        },
                        "trainer": {"epochs": 1},
                        "experiment": {
                            "variant": "main_outcomes",
                            "protocol_hash": "official_cl_benchmark_v3",
                            "asset_manifest_hash": "a" * 64,
                        },
                    }
                ),
                encoding="utf-8",
            )
            (run / "metrics" / "summary.json").write_text(
                json.dumps(
                    {
                        "aa": 0.7,
                        "bwt": -0.1,
                        "fm": 0.1,
                        "immediate_acquisition": 0.8,
                    }
                ),
                encoding="utf-8",
            )
            (run / "metrics" / "task_score_matrix.csv").write_text(
                "stage,dbpedia,amazon,yahoo,agnews\n"
                "1,0.8,,,\n"
                "2,0.7,0.8,,\n"
                "3,0.7,0.7,0.8,\n"
                "4,0.7,0.7,0.7,0.7\n",
                encoding="utf-8",
            )

            row = load_revision_runs(Path(directory))[0]

            self.assertEqual(row["la"], 0.8)
            self.assertEqual(row["invalid_count"], 3)
            self.assertEqual(row["invalid_rate"], 0.1)
            self.assertEqual(len(row["task_score_matrix"]), 4)
            self.assertIsNone(row["task_score_matrix"][0][1])


if __name__ == "__main__":
    unittest.main()
