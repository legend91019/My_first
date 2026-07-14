import json
import tempfile
import unittest
from pathlib import Path

from sfor_cl.runtime.assets import (
    AssetVerificationError,
    build_snapshot_lock,
    redact_secret,
    verify_model_metadata,
    verify_snapshot_lock,
    write_lock,
)


class AssetLockTest(unittest.TestCase):
    def test_local_snapshot_round_trip_and_corruption_detection(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text('{"hidden_size": 8}', encoding="utf-8")
            (root / "tokenizer.json").write_text("tokens", encoding="utf-8")
            lock = build_snapshot_lock(root, "alias", "owner/repository", "abc123")
            path = root / "lock.json"

            write_lock(path, lock)
            verify_snapshot_lock(root, json.loads(path.read_text(encoding="utf-8")))
            (root / "tokenizer.json").write_text("corrupted", encoding="utf-8")

            with self.assertRaisesRegex(AssetVerificationError, "tokenizer.json"):
                verify_snapshot_lock(root, lock)

    def test_secret_is_never_returned_verbatim(self) -> None:
        secret = "hf_0123456789secret"

        self.assertNotIn(
            secret, redact_secret(f"Authorization: Bearer {secret}", secret)
        )

    def test_model_metadata_rejects_wrong_architecture(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(
                json.dumps(
                    {
                        "architectures": ["WrongModel"],
                        "hidden_size": 8,
                        "num_hidden_layers": 2,
                    }
                ),
                encoding="utf-8",
            )
            (root / "tokenizer.json").write_text("{}", encoding="utf-8")

            with self.assertRaisesRegex(AssetVerificationError, "architecture"):
                verify_model_metadata(
                    root,
                    {
                        "architecture": "ExpectedModel",
                        "hidden_size": 8,
                        "num_hidden_layers": 2,
                    },
                )


if __name__ == "__main__":
    unittest.main()
