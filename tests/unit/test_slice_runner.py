import json
import tempfile
import unittest
from pathlib import Path

from scripts.run_revision_slice import prepare_execution_cells
from sfor_cl.runtime.slice_runner import (
    build_command,
    completed_cell_ids,
    select_cells,
)


class SliceRunnerTest(unittest.TestCase):
    def test_select_cells_filters_the_first_qwen3_main_group(self) -> None:
        cells = select_cells(
            "main",
            model="qwen3_4b_base",
            benchmark="standard_cl_4",
            order="order_1",
            seed=42,
        )

        self.assertEqual(len(cells), 14)
        self.assertEqual(
            tuple(cell.method for cell in cells),
            (
                "seq_lora",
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
                "olora_bsr",
                "sd_lora_bsr",
            ),
        )
        self.assertEqual({cell.model for cell in cells}, {"qwen3_4b_base"})
        self.assertEqual({cell.order for cell in cells}, {"order_1"})
        self.assertEqual({cell.seed for cell in cells}, {42})
        self.assertEqual({cell.variant for cell in cells}, {"main_outcomes"})

    def test_completed_cell_ids_only_include_complete_manifests(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            complete = root / "complete"
            complete.mkdir()
            (complete / "manifest.json").write_text(
                json.dumps({"status": "complete"}), encoding="utf-8"
            )
            (complete / "resolved_config.yaml").write_text(
                json.dumps({"experiment": {"cell_id": "cell-complete"}}),
                encoding="utf-8",
            )
            running = root / "running"
            running.mkdir()
            (running / "manifest.json").write_text(
                json.dumps({"status": "running"}), encoding="utf-8"
            )
            (running / "resolved_config.yaml").write_text(
                json.dumps({"experiment": {"cell_id": "cell-running"}}),
                encoding="utf-8",
            )

            self.assertEqual(completed_cell_ids(root), {"cell-complete"})

    def test_build_command_replaces_python_executable(self) -> None:
        cells = select_cells(
            "main",
            model="qwen3_4b_base",
            benchmark="standard_cl_4",
            order="order_1",
            seed=42,
        )

        command = build_command(cells[0], "/opt/env/bin/python")

        self.assertEqual(command[0], "/opt/env/bin/python")
        self.assertEqual(command[1:4], ["-m", "sfor_cl.cli", "run"])
        self.assertIn("experiment.variant=main_outcomes", command)

    def test_main_execution_requires_a_selection_lock(self) -> None:
        cells = select_cells(
            "main",
            model="qwen3_4b_base",
            benchmark="standard_cl_4",
            order="order_1",
            seed=42,
        )
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing.json"
            with self.assertRaisesRegex(FileNotFoundError, "selection lock"):
                prepare_execution_cells("main", cells, missing)


if __name__ == "__main__":
    unittest.main()
