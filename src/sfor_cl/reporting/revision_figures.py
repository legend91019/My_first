from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from sfor_cl.reporting.aggregate import aggregate_three_seeds
from sfor_cl.reporting.style import COLORS, apply_paper_style


def _pyplot() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _save(figure: Any, stem: Path) -> tuple[Path, Path]:
    stem.parent.mkdir(parents=True, exist_ok=True)
    outputs = (stem.with_suffix(".pdf"), stem.with_suffix(".png"))
    for path in outputs:
        figure.savefig(path)
    return outputs


def _require(rows: list[dict[str, Any]], columns: tuple[str, ...]) -> None:
    if not rows:
        raise ValueError("revision figure received no rows")
    for index, row in enumerate(rows):
        missing = set(columns) - set(row)
        if missing:
            raise ValueError(f"revision figure row {index} missing {sorted(missing)}")


def render_stability_plasticity_figures(
    rows: list[dict[str, Any]], stem: Path
) -> tuple[Path, ...]:
    plt = _pyplot()

    required = (
        "seed",
        "model",
        "benchmark",
        "method",
        "immediate_acquisition",
        "negative_intransigence",
        "bwt",
    )
    _require(rows, required)
    apply_paper_style()
    outputs: list[Path] = []
    for model in sorted({str(row["model"]) for row in rows}):
        for benchmark in sorted(
            {str(row["benchmark"]) for row in rows if row["model"] == model}
        ):
            selected = [
                row
                for row in rows
                if row["model"] == model and row["benchmark"] == benchmark
            ]
            figure, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
            for axis, x_column, x_label in zip(
                axes,
                ("immediate_acquisition", "negative_intransigence"),
                ("Immediate task acquisition (LA)", "-Intransigence"),
                strict=True,
            ):
                x_rows = aggregate_three_seeds(selected, ("method",), x_column)
                y_rows = aggregate_three_seeds(selected, ("method",), "bwt")
                y_by_method = {row["method"]: row for row in y_rows}
                for x_row in x_rows:
                    method = str(x_row["method"])
                    y_row = y_by_method[method]
                    axis.errorbar(
                        float(x_row[f"{x_column}_mean"]),
                        float(y_row["bwt_mean"]),
                        xerr=float(x_row[f"{x_column}_std"]),
                        yerr=float(y_row["bwt_std"]),
                        marker="o",
                        linestyle="none",
                        capsize=2,
                        color=COLORS.get(method, "#4B5563"),
                        label=method,
                    )
                axis.axhline(0.0, color="#9CA3AF", linewidth=0.8)
                axis.set_xlabel(x_label)
                axis.set_ylabel("Backward transfer (BWT)")
                axis.grid(color="#E5E7EB", linewidth=0.6)
            handles, labels = axes[1].get_legend_handles_labels()
            figure.legend(handles, labels, frameon=False, loc="lower center", ncol=5)
            figure.suptitle(f"{model} | {benchmark}")
            figure.subplots_adjust(bottom=0.28, wspace=0.32)
            outputs.extend(
                _save(figure, stem.with_name(f"{stem.name}_{model}_{benchmark}"))
            )
            plt.close(figure)
    return tuple(outputs)


def _collapse_stage_rows(
    rows: list[dict[str, Any]], metrics: tuple[str, ...]
) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if int(row["evaluated_at_stage"]) <= int(row["learned_at_stage"]):
            continue
        key = (row["method"], row["seed"], row["evaluated_at_stage"])
        grouped[key].append(row)
    collapsed: list[dict[str, Any]] = []
    for (method, seed, stage), group in grouped.items():
        collapsed.append(
            {
                "method": method,
                "seed": seed,
                "evaluated_at_stage": stage,
                **{
                    metric: float(np.mean([float(row[metric]) for row in group]))
                    for metric in metrics
                },
            }
        )
    return collapsed


def render_mechanism_figure(
    step_rows: list[dict[str, Any]],
    stage_rows: list[dict[str, Any]],
    stem: Path,
) -> tuple[Path, ...]:
    plt = _pyplot()

    step_metrics = (
        "ba_norm",
        "task_delta_ba_norm",
        "output_perturbation_norm",
        "old_task_projection_energy",
    )
    stage_metrics = ("old_task_logits_kl", "score_change_since_acquisition")
    _require(step_rows, ("seed", "method", "optimizer_step", *step_metrics))
    _require(
        stage_rows,
        (
            "seed",
            "method",
            "learned_at_stage",
            "evaluated_at_stage",
            *stage_metrics,
        ),
    )
    collapsed_stages = _collapse_stage_rows(stage_rows, stage_metrics)
    if not collapsed_stages:
        raise ValueError("mechanism figure has no old-task stage rows")
    apply_paper_style()
    figure, axes = plt.subplots(2, 3, figsize=(10.0, 5.8))
    panels = (
        (step_rows, "optimizer_step", "ba_norm", "||BA||"),
        (
            step_rows,
            "optimizer_step",
            "task_delta_ba_norm",
            "||Delta BA|| since task start",
        ),
        (
            step_rows,
            "optimizer_step",
            "output_perturbation_norm",
            "RMS ||Delta(BA)x_old||",
        ),
        (
            step_rows,
            "optimizer_step",
            "old_task_projection_energy",
            "Old-subspace energy ratio",
        ),
        (
            collapsed_stages,
            "evaluated_at_stage",
            "old_task_logits_kl",
            "Old-task logits KL",
        ),
        (
            collapsed_stages,
            "evaluated_at_stage",
            "score_change_since_acquisition",
            "Old-task score change",
        ),
    )
    for axis, (source, x_column, metric, title) in zip(axes.flat, panels, strict=True):
        aggregate = aggregate_three_seeds(source, ("method", x_column), metric)
        for method in sorted({str(row["method"]) for row in aggregate}):
            selected = [row for row in aggregate if row["method"] == method]
            selected.sort(key=lambda row: float(row[x_column]))
            x = [float(row[x_column]) for row in selected]
            mean = [float(row[f"{metric}_mean"]) for row in selected]
            std = [float(row[f"{metric}_std"]) for row in selected]
            color = COLORS.get(method, "#4B5563")
            axis.plot(x, mean, marker="o", markersize=3, color=color, label=method)
            axis.fill_between(
                x, np.subtract(mean, std), np.add(mean, std), color=color, alpha=0.15
            )
        axis.set_title(title)
        axis.set_xlabel(x_column.replace("_", " ").title())
        axis.grid(axis="y", color="#E5E7EB", linewidth=0.6)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, frameon=False, loc="lower center", ncol=4)
    figure.subplots_adjust(bottom=0.14, hspace=0.42, wspace=0.3)
    outputs = _save(figure, stem)
    plt.close(figure)
    return outputs


def render_mechanism_trace_v1(
    rows: list[dict[str, Any]],
    stem: Path,
    *,
    expected_methods: tuple[str, ...] | None = None,
) -> tuple[Path, Path]:
    import pandas as pd

    from sfor_cl.reporting.mechanism_trace import render_mechanism_trace_panels

    kwargs = {} if expected_methods is None else {"expected_methods": expected_methods}
    return render_mechanism_trace_panels(pd.DataFrame(rows), stem, **kwargs)
