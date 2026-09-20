import hashlib
import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from scripts.run_revision_slice import prepare_execution_cells
from sfor_cl.config.presets import compose_paper_config
from sfor_cl.runtime.manifest import config_hash
from sfor_cl.runtime.slice_runner import (
    build_command,
    completed_cell_ids,
    select_cells,
)
from sfor_cl.runtime.validation_selection import load_deployment_identity

DEPLOYMENT_IDENTITY = {
    "commit_sha": "1" * 40,
    "tree_sha": "2" * 40,
    "archive_sha256": "3" * 64,
}


def _deployment_record(root: Path) -> Path:
    tracked = root / "deployment_marker.txt"
    tracked.write_text("deployed\n", encoding="utf-8")
    tracked_files = [
        {
            "path": tracked.name,
            "git_blob": "4" * 40,
            "sha256": hashlib.sha256(tracked.read_bytes()).hexdigest(),
            "size": tracked.stat().st_size,
        }
    ]
    manifest_hash = hashlib.sha256(
        json.dumps(tracked_files, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    path = root / "DEPLOYMENT.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                **DEPLOYMENT_IDENTITY,
                "tracked_file_manifest_sha256": manifest_hash,
                "tracked_files": tracked_files,
            }
        ),
        encoding="utf-8",
    )
    return path


class SliceRunnerTest(unittest.TestCase):
    def test_select_cells_filters_the_first_qwen3_main_group(self) -> None:
        cells = select_cells(
            "main",
            model="qwen3_4b_base",
            benchmark="official_cl_benchmark_v3",
            order="order_1",
            seed=42,
        )

        self.assertEqual(len(cells), 15)
        self.assertNotIn("cl_lora", {cell.method for cell in cells})
        self.assertEqual(
            tuple(cell.method for cell in cells),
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
                "gorp",
                "sfor",
                "mature_sfor",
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

    def test_completed_cells_require_matching_config_and_artifacts(self) -> None:
        cell = select_cells(
            "main",
            model="qwen3_4b_base",
            benchmark="official_cl_benchmark_v3",
            method="seq_lora",
            order="order_1",
            seed=42,
        )[0]
        expected = asdict(compose_paper_config(cell.command().split()[4:]))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            valid = root / "valid"
            (valid / "metrics").mkdir(parents=True)
            (valid / "metrics" / "task_score_matrix.csv").write_text("score")
            (valid / "metrics" / "summary.json").write_text("{}")
            for index, task in enumerate(expected["benchmark"]["tasks"]):
                stage = valid / "stages" / f"stage_{index + 1:02d}"
                stage.mkdir(parents=True)
                (stage / "stage.json").write_text(
                    json.dumps({"stage_index": index, "task": task["name"]})
                )
                (stage / "training_state.pt").write_bytes(b"checkpoint")
            (valid / "manifest.json").write_text(
                json.dumps(
                    {"status": "complete", "config_hash": config_hash(expected)}
                )
            )
            (valid / "resolved_config.yaml").write_text(json.dumps(expected))
            stale = root / "stale"
            stale.mkdir()
            stale_config = json.loads(json.dumps(expected))
            stale_config["method"]["name"] = "ewc"
            (stale / "manifest.json").write_text(
                json.dumps(
                    {
                        "status": "complete",
                        "config_hash": config_hash(stale_config),
                    }
                )
            )
            (stale / "resolved_config.yaml").write_text(json.dumps(stale_config))

            completed = completed_cell_ids(root, (cell,))

        self.assertEqual(completed, {cell.cell_id})

    def test_completed_cells_match_a_custom_output_root(self) -> None:
        cell = select_cells(
            "main",
            model="qwen3_4b_base",
            benchmark="official_cl_benchmark_v3",
            method="seq_lora",
            order="order_1",
            seed=42,
        )[0]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            overrides = cell.command().split()[4:]
            overrides.append(f"experiment.output_root={root.as_posix()}")
            expected = asdict(compose_paper_config(overrides))
            valid = root / "valid"
            (valid / "metrics").mkdir(parents=True)
            (valid / "metrics" / "task_score_matrix.csv").write_text("score")
            (valid / "metrics" / "summary.json").write_text("{}")
            for index, task in enumerate(expected["benchmark"]["tasks"]):
                stage = valid / "stages" / f"stage_{index + 1:02d}"
                stage.mkdir(parents=True)
                (stage / "stage.json").write_text(
                    json.dumps({"stage_index": index, "task": task["name"]})
                )
                (stage / "training_state.pt").write_bytes(b"checkpoint")
            (valid / "manifest.json").write_text(
                json.dumps(
                    {"status": "complete", "config_hash": config_hash(expected)}
                )
            )
            (valid / "resolved_config.yaml").write_text(json.dumps(expected))

            completed = completed_cell_ids(
                root,
                (cell,),
                output_root=root,
            )

        self.assertEqual(completed, {cell.cell_id})

    def test_deferred_cell_is_resumable_after_all_training_stages(self) -> None:
        cell = select_cells(
            "olora_hard_protection_v1",
            method="olora_hard_only",
            order="order_2",
            seed=42,
        )[0]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            overrides = cell.command().split()[4:]
            overrides.append(f"experiment.output_root={root.as_posix()}")
            expected = asdict(compose_paper_config(overrides))
            run = root / "trained"
            for index, task in enumerate(expected["benchmark"]["tasks"]):
                stage = run / "stages" / f"stage_{index + 1:02d}"
                stage.mkdir(parents=True)
                (stage / "stage.json").write_text(
                    json.dumps({"stage_index": index, "task": task["name"]})
                )
                (stage / "training_state.pt").write_bytes(b"checkpoint")
            checksums = {
                path.relative_to(run).as_posix(): hashlib.sha256(
                    path.read_bytes()
                ).hexdigest()
                for path in run.glob("stages/*/training_state.pt")
            }
            (run / "checksums.json").write_text(json.dumps(checksums))
            (run / "manifest.json").write_text(
                json.dumps(
                    {"status": "trained", "config_hash": config_hash(expected)}
                )
            )
            (run / "resolved_config.yaml").write_text(json.dumps(expected))

            completed = completed_cell_ids(
                root, (cell,), output_root=root
            )

        self.assertEqual(completed, {cell.cell_id})

    def test_deferred_trained_cell_requires_checkpoint_checksums(self) -> None:
        cell = select_cells(
            "olora_hard_protection_v1",
            method="olora_hard_only",
            order="order_2",
            seed=42,
        )[0]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            overrides = cell.command().split()[4:]
            overrides.append(f"experiment.output_root={root.as_posix()}")
            expected = asdict(compose_paper_config(overrides))
            run = root / "trained"
            for index, task in enumerate(expected["benchmark"]["tasks"]):
                stage = run / "stages" / f"stage_{index + 1:02d}"
                stage.mkdir(parents=True)
                (stage / "stage.json").write_text(
                    json.dumps({"stage_index": index, "task": task["name"]})
                )
                (stage / "training_state.pt").write_bytes(b"checkpoint")
            (run / "manifest.json").write_text(
                json.dumps(
                    {"status": "trained", "config_hash": config_hash(expected)}
                )
            )
            (run / "resolved_config.yaml").write_text(json.dumps(expected))

            without_checksums = completed_cell_ids(
                root, (cell,), output_root=root
            )
            (run / "checksums.json").write_text(
                json.dumps(
                    {
                        path.relative_to(run).as_posix(): "0" * 64
                        for path in run.glob("stages/*/training_state.pt")
                    }
                )
            )
            with_wrong_checksums = completed_cell_ids(
                root, (cell,), output_root=root
            )

        self.assertEqual(without_checksums, set())
        self.assertEqual(with_wrong_checksums, set())

    def test_build_command_replaces_python_executable(self) -> None:
        cells = select_cells(
            "main",
            model="qwen3_4b_base",
            benchmark="official_cl_benchmark_v3",
            order="order_1",
            seed=42,
        )

        command = build_command(cells[0], "/opt/env/bin/python")

        self.assertEqual(command[0], "/opt/env/bin/python")
        self.assertEqual(command[1:4], ["-m", "sfor_cl.cli", "run"])
        self.assertIn("experiment.variant=main_outcomes", command)

    def test_build_command_propagates_output_root(self) -> None:
        cells = select_cells(
            "main",
            model="qwen3_4b_base",
            benchmark="official_cl_benchmark_v3",
            method="seq_lora",
            order="order_1",
            seed=42,
        )

        command = build_command(
            cells[0],
            "/opt/env/bin/python",
            output_root=Path("/tmp/custom-runs"),
        )

        self.assertIn("experiment.output_root=/tmp/custom-runs", command)

    def test_build_command_replaces_existing_output_root(self) -> None:
        cells = select_cells(
            "olora_hard_protection_v1",
            method="olora_hard_only",
            order="order_2",
            seed=42,
        )

        command = build_command(
            cells[0],
            "/opt/env/bin/python",
            output_root=Path("/tmp/release-runs"),
        )

        output_root_overrides = [
            argument
            for argument in command
            if argument.startswith("experiment.output_root=")
        ]
        self.assertEqual(
            output_root_overrides,
            ["experiment.output_root=/tmp/release-runs"],
        )

    def test_main_execution_requires_a_selection_lock(self) -> None:
        cells = select_cells(
            "main",
            model="qwen3_4b_base",
            benchmark="official_cl_benchmark_v3",
            order="order_1",
            seed=42,
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            missing = root / "missing.json"
            with self.assertRaisesRegex(FileNotFoundError, "selection lock"):
                prepare_execution_cells(
                    "main", cells, missing, _deployment_record(root)
                )

    def test_validation_execution_records_the_current_deployment(self) -> None:
        cells = select_cells(
            "baseline_validation",
            method="ewc",
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            deployment = _deployment_record(root)

            selected = prepare_execution_cells(
                "baseline_validation", cells, root / "unused.json", deployment
            )
            self.assertEqual(
                load_deployment_identity(deployment), DEPLOYMENT_IDENTITY
            )

        for cell in selected:
            self.assertIn(
                'experiment.deployment_commit="' + "1" * 40 + '"',
                cell.overrides,
            )

    def test_execution_rejects_a_tampered_deployed_file(self) -> None:
        cells = select_cells("baseline_validation", method="ewc")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            deployment = _deployment_record(root)
            (root / "deployment_marker.txt").write_text(
                "tampered\n", encoding="utf-8"
            )

            with self.assertRaisesRegex(ValueError, "tracked file"):
                prepare_execution_cells(
                    "baseline_validation", cells, root / "unused.json", deployment
                )

    def test_fixed_total_execution_applies_the_main_selection_lock(self) -> None:
        cells = select_cells(
            "fixed_total_rank",
            model="qwen3_4b_base",
            benchmark="official_cl_benchmark_v3",
            method="inflora",
            order="order_1",
            seed=42,
        )
        lock = Path("selection.json")

        with patch(
            "scripts.run_revision_slice.apply_validation_selection_lock",
            return_value=cells,
        ) as apply_lock, tempfile.TemporaryDirectory() as directory:
            deployment = _deployment_record(Path(directory))
            selected = prepare_execution_cells(
                "fixed_total_rank", cells, lock, deployment
            )

        self.assertEqual(selected, cells)
        apply_lock.assert_called_once_with(
            cells, lock, deployment_identity=DEPLOYMENT_IDENTITY
        )

    def test_mechanism_execution_records_the_current_deployment(self) -> None:
        cells = select_cells(
            "mechanism_trace_v1", method="projected_lora", seed=42
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            selected = prepare_execution_cells(
                "mechanism_trace_v1",
                cells,
                root / "unused.json",
                _deployment_record(root),
            )

        self.assertIn(
            'experiment.deployment_commit="' + "1" * 40 + '"',
            selected[0].overrides,
        )

    def test_second_backbone_v2_execution_records_the_current_deployment(self) -> None:
        cells = select_cells(
            "second_backbone_order1_v2",
            model="mistral_7b_base",
            method="sfor",
            seed=42,
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            selected = prepare_execution_cells(
                "second_backbone_order1_v2",
                cells,
                root / "unused.json",
                _deployment_record(root),
            )

        self.assertIn(
            'experiment.deployment_commit="' + "1" * 40 + '"',
            selected[0].overrides,
        )

    def test_two_task_mechanism_cell_is_complete_with_trace_artifacts(self) -> None:
        cell = select_cells(
            "mechanism_trace_v1", method="projected_lora", seed=42
        )[0]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            overrides = cell.command().split()[4:]
            overrides.append(f"experiment.output_root={root.as_posix()}")
            expected = asdict(compose_paper_config(overrides))
            valid = root / "valid"
            (valid / "metrics").mkdir(parents=True)
            (valid / "metrics" / "task_score_matrix.csv").write_text("score")
            (valid / "metrics" / "summary.json").write_text("{}")
            for index, task in enumerate(expected["benchmark"]["tasks"][:2]):
                stage = valid / "stages" / f"stage_{index + 1:02d}"
                stage.mkdir(parents=True)
                (stage / "stage.json").write_text(
                    json.dumps({"stage_index": index, "task": task["name"]})
                )
                (stage / "training_state.pt").write_bytes(b"checkpoint")
            anchor = valid / "stages" / "stage_01" / "mechanism_anchor.safetensors"
            anchor.write_bytes(b"anchor")
            (valid / "probes").mkdir()
            for name in (
                "task2_steps.parquet",
                "layers.parquet",
                "probe_manifest.json",
            ):
                (valid / "probes" / name).write_bytes(b"trace")
            (valid / "manifest.json").write_text(
                json.dumps(
                    {"status": "complete", "config_hash": config_hash(expected)}
                )
            )
            (valid / "resolved_config.yaml").write_text(json.dumps(expected))

            completed = completed_cell_ids(
                root, (cell,), output_root=root
            )

        self.assertEqual(completed, {cell.cell_id})

    def test_component_cells_require_mechanism_trace_artifacts(self) -> None:
        for recipe in ("olora_component_trace_v1", "olora_component_ablation_v1"):
            with self.subTest(recipe=recipe):
                cell = select_cells(recipe, method="olora_hard_only", seed=42)[0]
                with tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    overrides = cell.command().split()[4:]
                    overrides.append(f"experiment.output_root={root.as_posix()}")
                    expected = asdict(compose_paper_config(overrides))
                    valid = root / "valid"
                    (valid / "metrics").mkdir(parents=True)
                    (valid / "metrics" / "task_score_matrix.csv").write_text("score")
                    (valid / "metrics" / "summary.json").write_text("{}")
                    task_count = 2 if recipe.endswith("trace_v1") else 4
                    tasks = expected["benchmark"]["tasks"][:task_count]
                    for index, task in enumerate(tasks):
                        stage = valid / "stages" / f"stage_{index + 1:02d}"
                        stage.mkdir(parents=True)
                        (stage / "stage.json").write_text(
                            json.dumps({"stage_index": index, "task": task["name"]})
                        )
                        (stage / "training_state.pt").write_bytes(b"checkpoint")
                    anchor = (
                        valid
                        / "stages"
                        / "stage_01"
                        / "mechanism_anchor.safetensors"
                    )
                    anchor.write_bytes(b"anchor")
                    (valid / "probes").mkdir()
                    for name in (
                        "task2_steps.parquet",
                        "layers.parquet",
                        "probe_manifest.json",
                    ):
                        (valid / "probes" / name).write_bytes(b"trace")
                    (valid / "manifest.json").write_text(
                        json.dumps(
                            {"status": "complete", "config_hash": config_hash(expected)}
                        )
                    )
                    (valid / "resolved_config.yaml").write_text(json.dumps(expected))
                    completed = completed_cell_ids(root, (cell,), output_root=root)
                self.assertEqual(completed, {cell.cell_id})


if __name__ == "__main__":
    unittest.main()
