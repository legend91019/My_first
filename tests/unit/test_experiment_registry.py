import unittest

from sfor_cl.config.presets import compose_paper_config
from sfor_cl.runtime.experiments import ALL_ARTIFACTS, PAPER_SEEDS, expand_recipe
from sfor_cl.runtime.planner import CoverageError, verify_coverage


class ExperimentRegistryTest(unittest.TestCase):
    def test_every_numbered_paper_artifact_is_registered(self) -> None:
        expected = {f"table_{number:02d}" for number in range(1, 20)}
        expected |= {f"figure_{number:02d}" for number in range(1, 10)}

        self.assertEqual(set(ALL_ARTIFACTS), expected)

    def test_all_expansion_contains_exact_paper_seeds(self) -> None:
        cells = expand_recipe("all")

        stochastic = [cell for cell in cells if cell.seed is not None]
        self.assertTrue(stochastic)
        self.assertEqual({cell.seed for cell in stochastic}, set(PAPER_SEEDS))

    def test_cells_have_stable_unique_ids(self) -> None:
        cells = expand_recipe("all")

        self.assertEqual(len({cell.cell_id for cell in cells}), len(cells))
        self.assertTrue(
            all(
                cell.command().startswith("python -m sfor_cl.cli run") for cell in cells
            )
        )

    def test_missing_artifact_is_reported(self) -> None:
        cells = tuple(
            cell for cell in expand_recipe("all") if "figure_09" not in cell.artifacts
        )

        with self.assertRaisesRegex(CoverageError, "figure_09"):
            verify_coverage(cells)

    def test_every_trainable_cell_composes_to_a_valid_config(self) -> None:
        for cell in expand_recipe("all"):
            if cell.seed is None:
                continue
            overrides = [
                f"experiment=paper/{cell.recipe}",
                f"model={cell.model}",
                f"benchmark={cell.benchmark}",
                f"method={cell.method}",
                f"trainer.epochs={cell.epochs}",
                f"method.rank={cell.rank}",
                f"benchmark.order={cell.order}",
                f"experiment.variant={cell.variant}",
                f"seed={cell.seed}",
            ]
            with self.subTest(cell=cell.cell_id):
                compose_paper_config(overrides)


if __name__ == "__main__":
    unittest.main()
