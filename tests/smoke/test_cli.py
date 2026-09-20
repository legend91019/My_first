import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).parents[2]


class CliSmokeTest(unittest.TestCase):
    def run_cli(
        self, *arguments: str, cwd: Path | None = None
    ) -> subprocess.CompletedProcess[str]:
        environment = dict(os.environ)
        environment["PYTHONPATH"] = str(ROOT / "src")
        return subprocess.run(
            [sys.executable, "-m", "sfor_cl.cli", *arguments],
            capture_output=True,
            text=True,
            check=False,
            cwd=cwd,
            env=environment,
        )

    def test_run_dry_run_resolves_model_method_seed_and_growth(self) -> None:
        process = self.run_cli(
            "run",
            "model=qwen2_5_3b_instruct",
            "method=mature_sfor",
            "seed=2026",
            "--dry-run",
        )

        self.assertEqual(process.returncode, 0, process.stderr)
        config = json.loads(process.stdout)
        self.assertEqual(config["model"]["alias"], "qwen2_5_3b_instruct")
        self.assertEqual(config["method"]["expansion_step"], 2)
        self.assertEqual(config["method"]["max_rank"], 13)
        self.assertEqual(config["seed"], 2026)

    def test_prepare_dry_run_lists_commands_without_downloading(self) -> None:
        process = self.run_cli("prepare", "benchmark=trace", "--dry-run")

        self.assertEqual(process.returncode, 0, process.stderr)
        payload = json.loads(process.stdout)
        self.assertIn("python model/download.py", payload["model_command"])
        self.assertEqual(len(payload["data_commands"]), 5)

    def test_report_wrapper_exposes_help_without_full_ml_environment(self) -> None:
        environment = dict(os.environ)
        environment["PYTHONPATH"] = str(ROOT / "src")
        process = subprocess.run(
            [sys.executable, "scripts/report.py", "--help"],
            capture_output=True,
            text=True,
            check=False,
            cwd=ROOT,
            env=environment,
        )

        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertIn("usage:", process.stdout)

    def test_real_run_fails_before_torch_with_exact_missing_model_command(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            process = self.run_cli("run", "benchmark=trace", cwd=Path(directory))

        self.assertNotEqual(process.returncode, 0)
        self.assertIn("python model/download.py qwen3_4b_base", process.stderr)


if __name__ == "__main__":
    unittest.main()
