from pathlib import Path
from typing import Any

import numpy as np

from sfor_cl.reporting.aggregate import aggregate_three_seeds
from sfor_cl.reporting.style import COLORS, apply_paper_style

REQUIRED_COLUMNS = frozenset({"seed", "method", "order", "k_layer", "aa", "bwt"})


def render(rows: list[dict[str, Any]], stem: Path) -> tuple[Path, Path]:
    import matplotlib.pyplot as plt

    for index, row in enumerate(rows):
        missing = REQUIRED_COLUMNS - set(row)
        if missing:
            raise ValueError(f"Figure 6 row {index} missing {sorted(missing)}")
    apply_paper_style()
    figure, axis = plt.subplots(figsize=(5.2, 3.8))
    groups = sorted({(str(row["order"]), str(row["method"])) for row in rows})
    for order, method in groups:
        selected = [
            row
            for row in rows
            if str(row["order"]) == order and str(row["method"]) == method
        ]
        aa = aggregate_three_seeds(selected, ("order", "method", "k_layer"), "aa")
        bwt = aggregate_three_seeds(selected, ("order", "method", "k_layer"), "bwt")
        x = np.array([row["aa_mean"] for row in aa], dtype=float)
        y = np.array([row["bwt_mean"] for row in bwt], dtype=float)
        label = f"{method} ({order})"
        axis.plot(x, y, marker="o", label=label, color=COLORS.get(method))
        for x_value, y_value, row in zip(x, y, aa, strict=True):
            axis.annotate(f"k={row['k_layer']}", (x_value, y_value), fontsize=7)
    axis.axhline(0.0, color="#9CA3AF", linewidth=0.8)
    axis.set_xlabel("Overall average accuracy")
    axis.set_ylabel("Backward transfer")
    axis.set_title("Dual-sequence capacity-stability Pareto frontier")
    axis.grid(color="#E5E7EB", linewidth=0.6)
    axis.legend(frameon=False, fontsize=7)
    outputs = (stem.with_suffix(".pdf"), stem.with_suffix(".png"))
    stem.parent.mkdir(parents=True, exist_ok=True)
    for path in outputs:
        figure.savefig(path)
    plt.close(figure)
    return outputs
