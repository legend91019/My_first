import tempfile
import unittest
from pathlib import Path

from sfor_cl.reporting.figures import render_figure


def synthetic_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for seed_index, seed in enumerate((42, 2026, 38)):
        for x in (1, 2, 3):
            for method_index, method in enumerate(("olora", "sfor", "mature_sfor")):
                rows.append(
                    {
                        "seed": seed,
                        "method": method,
                        "model": "llama2_7b_hf" if x % 2 else "qwen2_5_3b_instruct",
                        "optimizer_step": x,
                        "epochs": x,
                        "stage": x,
                        "rank": (8, 64, 128)[method_index],
                        "k_layer": 4 * x,
                        "a_norm": 1.0 + seed_index + method_index + x,
                        "b_norm": 2.0 + seed_index + method_index + x,
                        "aa": 0.5 + 0.01 * x + 0.001 * seed_index,
                        "fm": 0.2 - 0.01 * x + 0.001 * method_index,
                        "representation_similarity": 0.9 - 0.02 * x,
                        "bwt": -0.1 + 0.01 * x,
                        "order": "order_1" if x % 2 else "order_3",
                    }
                )
    return rows


class PlotIntegrationTest(unittest.TestCase):
    def test_all_nine_figures_render_nonempty_pdf_and_png(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for number in range(1, 10):
                with self.subTest(figure=number):
                    outputs = render_figure(
                        number, synthetic_rows(), root / f"figure_{number:02d}"
                    )
                    self.assertEqual(
                        {path.suffix for path in outputs}, {".pdf", ".png"}
                    )
                    self.assertTrue(all(path.stat().st_size > 1000 for path in outputs))


if __name__ == "__main__":
    unittest.main()
