from pathlib import Path
from typing import Any

from sfor_cl.reporting.style import apply_paper_style

REQUIRED_COLUMNS: frozenset[str] = frozenset()


def render(rows: list[dict[str, Any]], stem: Path) -> tuple[Path, Path]:
    del rows
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, Rectangle

    apply_paper_style()
    figure, axis = plt.subplots(figsize=(9, 3.4))
    axis.set_xlim(0, 10)
    axis.set_ylim(0, 4)
    axis.axis("off")
    boxes = [
        (0.3, 1.5, 1.7, 1.0, "Historical\nfeatures"),
        (2.5, 1.5, 1.7, 1.0, "Adaptive SVD\n$V_{core}$"),
        (4.7, 2.4, 1.8, 1.0, "Gradient\nprojection"),
        (4.7, 0.6, 1.8, 1.0, "Bounded SOBE\nnew $B$ columns"),
        (7.0, 1.5, 1.5, 1.0, "AdamW\nstep"),
        (8.8, 1.5, 0.9, 1.0, "WRP"),
    ]
    colors = ("#E5E7EB", "#DCEAF7", "#DFF2E8", "#FCE8D5", "#E5E7EB", "#DFF2E8")
    for (x, y, width, height, label), color in zip(boxes, colors, strict=True):
        axis.add_patch(
            Rectangle(
                (x, y),
                width,
                height,
                facecolor=color,
                edgecolor="#374151",
                linewidth=1.0,
            )
        )
        axis.text(x + width / 2, y + height / 2, label, ha="center", va="center")
    arrows = [
        ((2.0, 2.0), (2.5, 2.0)),
        ((4.2, 2.0), (4.7, 2.9)),
        ((4.2, 1.8), (4.7, 1.1)),
        ((6.5, 2.9), (7.0, 2.2)),
        ((6.5, 1.1), (7.0, 1.8)),
        ((8.5, 2.0), (8.8, 2.0)),
    ]
    for start, end in arrows:
        axis.add_patch(
            FancyArrowPatch(
                start, end, arrowstyle="->", mutation_scale=12, color="#374151"
            )
        )
    axis.text(
        5.6,
        3.75,
        "Mature SFOR task transition and optimizer update",
        ha="center",
        fontsize=12,
        weight="bold",
    )
    outputs = (stem.with_suffix(".pdf"), stem.with_suffix(".png"))
    stem.parent.mkdir(parents=True, exist_ok=True)
    for path in outputs:
        figure.savefig(path)
    plt.close(figure)
    return outputs
