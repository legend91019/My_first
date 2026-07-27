import json
import tempfile
import unittest
from pathlib import Path

from sfor_cl.reporting.aggregate import AggregationError, aggregate_three_seeds
from sfor_cl.reporting.load import load_runs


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
                        "experiment": {"variant": "k_20"},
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


if __name__ == "__main__":
    unittest.main()
