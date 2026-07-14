import tempfile
import unittest
from pathlib import Path

from sfor_cl.runtime.manifest import RunStore, stable_run_id


class TinySequenceArtifactTest(unittest.TestCase):
    def test_two_stages_are_atomic_and_resumable_only_with_same_config(self) -> None:
        config = {"experiment": "tiny", "seed": 42}
        with tempfile.TemporaryDirectory() as directory:
            store = RunStore(Path(directory), stable_run_id(config), config)

            store.initialize()
            store.write_stage(0, "task_a", {"score": 0.5})
            store.write_stage(1, "task_b", {"score": 0.75})
            store.finalize()

            self.assertTrue((store.root / "manifest.json").is_file())
            self.assertTrue(
                (store.root / "stages" / "stage_01" / "stage.json").is_file()
            )
            self.assertTrue(
                (store.root / "stages" / "stage_02" / "stage.json").is_file()
            )
            self.assertTrue((store.root / "checksums.json").is_file())
            store.assert_resumable(config)
            with self.assertRaisesRegex(RuntimeError, "config"):
                store.assert_resumable({"experiment": "different", "seed": 42})


if __name__ == "__main__":
    unittest.main()
