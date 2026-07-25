import tempfile
import unittest
from pathlib import Path

from sfor_cl.reporting.revision_figures import (
    render_mechanism_figure,
    render_stability_plasticity_figures,
)


class RevisionPlotTest(unittest.TestCase):
    def test_revision_figures_render_from_standardized_rows(self) -> None:
        seeds = (42, 2026, 38)
        stability_rows = [
            {
                "seed": seed,
                "model": "qwen3_4b_base",
                "benchmark": "trace",
                "method": method,
                "immediate_acquisition": 0.7 + offset,
                "negative_intransigence": -0.1 + offset,
                "bwt": -0.05 + offset,
            }
            for method, offset in (("olora", 0.0), ("sfor", 0.02))
            for seed in seeds
        ]
        step_rows = [
            {
                "seed": seed,
                "method": method,
                "optimizer_step": step,
                "ba_norm": 1.0 + step / 100,
                "task_delta_ba_norm": step / 100,
                "output_perturbation_norm": step / 200,
                "old_task_projection_energy": 0.2,
            }
            for method in ("olora", "sfor")
            for seed in seeds
            for step in (50, 100)
        ]
        stage_rows = [
            {
                "seed": seed,
                "method": method,
                "learned_at_stage": 1,
                "evaluated_at_stage": 2,
                "old_task_logits_kl": 0.03,
                "score_change_since_acquisition": -0.04,
            }
            for method in ("olora", "sfor")
            for seed in seeds
        ]

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            outputs = render_stability_plasticity_figures(
                stability_rows, root / "stability"
            )
            outputs += render_mechanism_figure(
                step_rows, stage_rows, root / "mechanism"
            )

            self.assertTrue(outputs)
            self.assertTrue(
                all(path.is_file() and path.stat().st_size > 0 for path in outputs)
            )


if __name__ == "__main__":
    unittest.main()
