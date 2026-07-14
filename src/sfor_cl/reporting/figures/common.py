from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from sfor_cl.reporting.aggregate import aggregate_three_seeds
from sfor_cl.reporting.style import COLORS, apply_paper_style


@dataclass(frozen=True, slots=True)
class FigureSpec:
    number: int
    title: str
    recipe: str
    x: str
    y: str
    series: str = "method"
    panel: str | None = None
    kind: str = "line"
    x_label: str = ""
    y_label: str = ""

    @property
    def required_columns(self) -> frozenset[str]:
        columns = {"seed", self.x, self.y, self.series}
        if self.panel:
            columns.add(self.panel)
        return frozenset(columns)


def _validate(rows: list[dict[str, Any]], spec: FigureSpec) -> None:
    if not rows:
        raise ValueError(f"Figure {spec.number} received no rows")
    for index, row in enumerate(rows):
        missing = spec.required_columns - set(row)
        if missing:
            raise ValueError(
                f"Figure {spec.number} row {index} missing {sorted(missing)}"
            )


def _save(figure: Any, stem: Path) -> tuple[Path, Path]:
    outputs = (stem.with_suffix(".pdf"), stem.with_suffix(".png"))
    stem.parent.mkdir(parents=True, exist_ok=True)
    for path in outputs:
        figure.savefig(path)
    return outputs


def render_line(
    rows: list[dict[str, Any]], spec: FigureSpec, stem: Path
) -> tuple[Path, Path]:
    import matplotlib.pyplot as plt

    _validate(rows, spec)
    apply_paper_style()
    panels = sorted({str(row[spec.panel]) for row in rows}) if spec.panel else [""]
    figure, axes = plt.subplots(
        1, len(panels), figsize=(4.0 * len(panels), 3.0), squeeze=False
    )
    for axis, panel in zip(axes[0], panels, strict=True):
        selected = [
            row for row in rows if not spec.panel or str(row[spec.panel]) == panel
        ]
        for series in sorted({str(row[spec.series]) for row in selected}):
            series_rows = [row for row in selected if str(row[spec.series]) == series]
            aggregate = aggregate_three_seeds(
                series_rows, (spec.x, spec.series), spec.y
            )
            x = [float(row[spec.x]) for row in aggregate]
            mean = [float(row[f"{spec.y}_mean"]) for row in aggregate]
            std = [float(row[f"{spec.y}_std"]) for row in aggregate]
            axis.plot(x, mean, marker="o", label=series, color=COLORS.get(series))
            axis.fill_between(x, np.subtract(mean, std), np.add(mean, std), alpha=0.15)
        axis.set_xlabel(spec.x_label or spec.x.replace("_", " ").title())
        axis.set_ylabel(spec.y_label or spec.y.replace("_", " ").title())
        axis.set_title(panel if panel else spec.title)
        axis.grid(axis="y", color="#D1D5DB", linewidth=0.6)
        axis.legend(frameon=False)
    figure.suptitle(spec.title if len(panels) > 1 else "")
    outputs = _save(figure, stem)
    plt.close(figure)
    return outputs


def render_heatmap(
    rows: list[dict[str, Any]], spec: FigureSpec, stem: Path
) -> tuple[Path, Path]:
    import matplotlib.pyplot as plt

    _validate(rows, spec)
    if spec.panel is None:
        raise ValueError("heatmap figures require a panel column")
    panel_column = spec.panel
    apply_paper_style()
    panels = sorted({str(row[spec.series]) for row in rows})
    figure, axes = plt.subplots(
        1, len(panels), figsize=(3.5 * len(panels), 3.0), squeeze=False
    )
    for axis, panel in zip(axes[0], panels, strict=True):
        selected = [row for row in rows if str(row[spec.series]) == panel]
        x_values = sorted({float(row[spec.x]) for row in selected})
        y_values = sorted({str(row[panel_column]) for row in selected})
        matrix = np.full((len(y_values), len(x_values)), np.nan)
        aggregate = aggregate_three_seeds(selected, (spec.x, panel_column), spec.y)
        for row in aggregate:
            matrix[
                y_values.index(str(row[panel_column])),
                x_values.index(float(row[spec.x])),
            ] = row[f"{spec.y}_mean"]
        image = axis.imshow(matrix, aspect="auto", cmap="viridis_r")
        axis.set_xticks(range(len(x_values)), labels=x_values)
        axis.set_yticks(range(len(y_values)), labels=y_values)
        axis.set_xlabel(spec.x_label or spec.x.title())
        axis.set_ylabel(panel_column.replace("_", " ").title())
        axis.set_title(panel)
        figure.colorbar(image, ax=axis, label=spec.y_label or spec.y.title())
    figure.suptitle(spec.title)
    outputs = _save(figure, stem)
    plt.close(figure)
    return outputs


def render_spec(
    rows: list[dict[str, Any]], spec: FigureSpec, stem: Path
) -> tuple[Path, Path]:
    return (
        render_heatmap(rows, spec, stem)
        if spec.kind == "heatmap"
        else render_line(rows, spec, stem)
    )
