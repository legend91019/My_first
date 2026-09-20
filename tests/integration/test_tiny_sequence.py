import json
import tempfile
import unittest
from pathlib import Path

from sfor_cl.runtime.manifest import RunStore, stable_run_id
from sfor_cl.training.checkpoint import save_torch_checkpoint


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

    def test_finalize_can_record_training_complete_without_claiming_evaluation(
        self,
    ) -> None:
        config = {"experiment": "deferred", "seed": 42}
        with tempfile.TemporaryDirectory() as directory:
            store = RunStore(Path(directory), stable_run_id(config), config)
            store.initialize()

            store.finalize(status="trained")

            manifest = json.loads((store.root / "manifest.json").read_text())
            self.assertEqual(manifest["status"], "trained")
            self.assertTrue((store.root / "checksums.json").is_file())

    def test_completed_stages_ignore_temporary_directories_and_reject_gaps(
        self,
    ) -> None:
        config = {"experiment": "tiny", "seed": 42}
        with tempfile.TemporaryDirectory() as directory:
            store = RunStore(Path(directory), stable_run_id(config), config)
            store.initialize()
            store.write_stage(
                0,
                "task_a",
                {"score": 0.5},
                artifacts=lambda stage: save_torch_checkpoint(
                    stage / "training_state.pt", {"method": {}}
                ),
            )
            temporary = store.root / "stages" / "stage_02.tmp"
            temporary.mkdir()
            (temporary / "stage.json").write_text("{}", encoding="utf-8")
            store.write_stage(
                1,
                "task_b",
                {"score": 0.6},
                artifacts=lambda stage: save_torch_checkpoint(
                    stage / "training_state.pt", {"method": {}}
                ),
            )

            stages = store.completed_stages()

            self.assertEqual(
                [(item.stage_index, item.task_name) for item in stages],
                [(0, "task_a"), (1, "task_b")],
            )
            store.write_stage(
                3,
                "task_d",
                {"score": 0.75},
                artifacts=lambda stage: save_torch_checkpoint(
                    stage / "training_state.pt", {"method": {}}
                ),
            )
            with self.assertRaisesRegex(RuntimeError, "gap"):
                store.completed_stages()


if __name__ == "__main__":
    unittest.main()
