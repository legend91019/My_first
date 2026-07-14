import json
import subprocess
import sys
import unittest


class PaperGridSmokeTest(unittest.TestCase):
    def test_verify_only_does_not_import_torch(self) -> None:
        process = subprocess.run(
            [
                sys.executable,
                "-m",
                "sfor_cl.cli",
                "reproduce",
                "experiment=paper/all",
                "--verify-only",
            ],
            check=False,
            capture_output=True,
            text=True,
        )

        self.assertEqual(process.returncode, 0, process.stderr)
        payload = json.loads(process.stdout)
        self.assertEqual(payload["missing_artifacts"], [])
        self.assertNotIn("torch", payload["loaded_ml_modules"])


if __name__ == "__main__":
    unittest.main()
