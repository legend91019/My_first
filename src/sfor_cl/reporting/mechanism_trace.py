from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sfor_cl.reporting.style import COLORS, apply_paper_style

MECHANISM_METHODS = (
    "projected_lora",
    "sfor",
    "olora",
    "olora_wrp_only",
    "olora_bsr",
)
OLORA_COMPONENT_METHODS = ("olora_hard_only", "olora_effective_only")
PROJECTED_ABLATION_METHODS = (
    "projected_lora",
    "projected_lora_wrp",
    "projected_lora_freeze_b",
    "sfor",
)
TRACE_SEEDS = (42, 2026, 38)
PAPER_EXCLUDED_METHODS = frozenset({"bod_projected_lora", "projected_lora_bsr"})


def _require_columns(frame: pd.DataFrame, columns: Sequence[str]) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"mechanism trace columns are missing: {missing}")


def _reject_excluded(frame: pd.DataFrame) -> None:
    if "method" not in frame:
        return
    excluded = set(frame["method"].astype(str)) & PAPER_EXCLUDED_METHODS
    if excluded:
        raise ValueError(
            f"paper-excluded methods entered mechanism reporting: {sorted(excluded)}"
        )


def validate_trace_cohort(
    frame: pd.DataFrame,
    *,
    expected_methods: tuple[str, ...] = MECHANISM_METHODS,
    expected_seeds: tuple[int, ...] = TRACE_SEEDS,
    expected_points: int | None = None,
) -> pd.DataFrame:
    required = (
        "method",
        "seed",
        "local_step",
        "relative_a_drift",
        "relative_b_drift",
        "effective_drift_norm",
        "old_subspace_drift_norm",
        "old_subspace_ratio",
        "full_vocab_kl",
        "task1_loss_delta",
        "task1_accuracy_delta",
    )
    _require_columns(frame, required)
    _reject_excluded(frame)
    if frame.empty:
        raise ValueError("mechanism trace cohort is empty")
    expected_axes = {
        (method, seed) for method in expected_methods for seed in expected_seeds
    }
    actual_axes = {
        (str(method), int(seed))
        for method, seed in frame[["method", "seed"]].itertuples(index=False)
    }
    if actual_axes != expected_axes:
        raise ValueError("mechanism trace cohort is incomplete or contains extra runs")
    schedules: set[tuple[int, ...]] = set()
    for _, group in frame.groupby(["method", "seed"], sort=False):
        steps = tuple(int(value) for value in group["local_step"])
        if len(set(steps)) != len(steps) or tuple(sorted(steps)) != steps:
            raise ValueError("mechanism trace steps must be sorted and unique per run")
        if not steps or steps[0] != 0:
            raise ValueError("mechanism trace must include Task-2 step zero")
        if expected_points is not None and len(steps) != expected_points:
            raise ValueError("mechanism trace run has an unexpected point count")
        schedules.add(steps)
    if len(schedules) != 1:
        raise ValueError("mechanism trace runs do not share one step schedule")
    numeric = frame[list(required[2:])].to_numpy(dtype=np.float64)
    if not np.isfinite(numeric).all():
        raise ValueError("mechanism trace contains NaN or Inf")
    return frame.copy()


def _pearson(left: np.ndarray, right: np.ndarray) -> float:
    if left.size != right.size or left.size < 2:
        raise ValueError("correlation vectors must align and contain two points")
    left_centered = left - left.mean()
    right_centered = right - right.mean()
    denominator = float(np.linalg.norm(left_centered) * np.linalg.norm(right_centered))
    if denominator <= np.finfo(np.float64).eps:
        return 0.0
    return float(np.dot(left_centered, right_centered) / denominator)


def _spearman(left: Sequence[float], right: Sequence[float]) -> float:
    left_rank = pd.Series(left, dtype=np.float64).rank(method="average").to_numpy()
    right_rank = pd.Series(right, dtype=np.float64).rank(method="average").to_numpy()
    return _pearson(left_rank, right_rank)


def _partial_spearman(
    left: Sequence[float], right: Sequence[float], control: Sequence[float]
) -> float:
    xy = _spearman(left, right)
    xz = _spearman(left, control)
    yz = _spearman(right, control)
    denominator = (1.0 - xz * xz) * (1.0 - yz * yz)
    if denominator <= np.finfo(np.float64).eps:
        return 0.0
    return float(np.clip((xy - xz * yz) / np.sqrt(denominator), -1.0, 1.0))


def compute_trace_correlations(
    frame: pd.DataFrame,
    *,
    expected_methods: tuple[str, ...] = MECHANISM_METHODS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    validated = validate_trace_cohort(frame, expected_methods=expected_methods)
    run_rows: list[dict[str, Any]] = []
    for (method, seed), group in validated.groupby(["method", "seed"], sort=False):
        step = group["local_step"].to_numpy(dtype=np.float64)
        drift = group["old_subspace_drift_norm"].to_numpy(dtype=np.float64)
        kl = group["full_vocab_kl"].to_numpy(dtype=np.float64)
        loss = group["task1_loss_delta"].to_numpy(dtype=np.float64)
        run_rows.append(
            {
                "method": str(method),
                "seed": int(seed),
                "n_points": len(group),
                "drift_vs_kl_spearman": _spearman(drift, kl),
                "drift_vs_loss_spearman": _spearman(drift, loss),
                "drift_vs_kl_step_controlled": _partial_spearman(drift, kl, step),
                "drift_vs_loss_step_controlled": _partial_spearman(drift, loss, step),
            }
        )
    run_table = pd.DataFrame(run_rows)
    metrics = tuple(
        column
        for column in run_table.columns
        if column not in {"method", "seed", "n_points"}
    )
    method_rows: list[dict[str, Any]] = []
    for method in expected_methods:
        group = run_table[run_table["method"] == method]
        row: dict[str, Any] = {"method": method, "n_seeds": len(group)}
        for metric in metrics:
            values = group[metric].to_numpy(dtype=np.float64)
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_std"] = float(values.std(ddof=1))
        method_rows.append(row)
    return run_table, pd.DataFrame(method_rows)


def _method_color(method: str) -> str:
    fallbacks = {
        "olora_wrp_only": "#B45309",
        "olora_bsr": "#7C3AED",
        "projected_lora_wrp": "#0F766E",
        "projected_lora_freeze_b": "#BE123C",
    }
    return COLORS.get(method, fallbacks.get(method, "#4B5563"))


def _step_mean_std(
    grouped: Any, steps: np.ndarray, metric: str
) -> tuple[np.ndarray, np.ndarray]:
    mean = grouped[metric].mean().reindex(steps).to_numpy(dtype=np.float64)
    std = grouped[metric].std(ddof=1).reindex(steps).to_numpy(dtype=np.float64)
    return mean, std


def render_mechanism_trace_panels(
    frame: pd.DataFrame,
    stem: Path,
    *,
    expected_methods: tuple[str, ...] = MECHANISM_METHODS,
) -> tuple[Path, Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    validated = validate_trace_cohort(frame, expected_methods=expected_methods)
    apply_paper_style()
    figure, axes = plt.subplots(2, 2, figsize=(10.2, 6.4))
    for method in expected_methods:
        selected = validated[validated["method"] == method]
        grouped = selected.groupby("local_step", sort=True)
        x = np.asarray(sorted(selected["local_step"].unique()), dtype=np.float64)
        color = _method_color(method)

        a_mean, a_std = _step_mean_std(grouped, x, "relative_a_drift")
        b_mean, b_std = _step_mean_std(grouped, x, "relative_b_drift")
        axes[0, 0].plot(x, a_mean, color=color, label=method)
        axes[0, 0].plot(x, b_mean, color=color, linestyle="--")
        axes[0, 0].fill_between(
            x, a_mean - a_std, a_mean + a_std, color=color, alpha=0.10
        )
        axes[0, 0].fill_between(
            x, b_mean - b_std, b_mean + b_std, color=color, alpha=0.06
        )

        effective_mean, effective_std = _step_mean_std(
            grouped, x, "effective_drift_norm"
        )
        axes[0, 1].plot(x, effective_mean, color=color)
        axes[0, 1].fill_between(
            x,
            effective_mean - effective_std,
            effective_mean + effective_std,
            color=color,
            alpha=0.12,
        )

        old_mean, old_std = _step_mean_std(grouped, x, "old_subspace_drift_norm")
        axes[1, 0].plot(x, old_mean, color=color)
        axes[1, 0].fill_between(
            x, old_mean - old_std, old_mean + old_std, color=color, alpha=0.12
        )

        kl_mean, kl_std = _step_mean_std(grouped, x, "full_vocab_kl")
        damage_mean, _ = _step_mean_std(grouped, x, "task1_accuracy_delta")
        axes[1, 1].plot(x, kl_mean, color=color)
        axes[1, 1].fill_between(
            x, kl_mean - kl_std, kl_mean + kl_std, color=color, alpha=0.12
        )
        axes[1, 1].plot(x, -damage_mean, color=color, linestyle="--", alpha=0.8)

    panels = (
        (axes[0, 0], "A/B factor drift", "Relative drift (A solid, B dashed)"),
        (axes[0, 1], "True effective update drift", "Frobenius norm"),
        (axes[1, 0], "Historical-subspace drift", "Frobenius norm"),
        (
            axes[1, 1],
            "Functional damage",
            "Old-logit KL (solid), accuracy drop (dashed)",
        ),
    )
    for axis, title, ylabel in panels:
        axis.set_title(title)
        axis.set_xlabel("Task-2 optimizer step")
        axis.set_ylabel(ylabel)
        axis.grid(axis="y", color="#E5E7EB", linewidth=0.6)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, frameon=False, loc="lower center", ncol=3)
    figure.subplots_adjust(bottom=0.18, hspace=0.38, wspace=0.30)
    stem.parent.mkdir(parents=True, exist_ok=True)
    pdf = stem.with_suffix(".pdf")
    png = stem.with_suffix(".png")
    figure.savefig(pdf, bbox_inches="tight")
    figure.savefig(png, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return pdf, png


def build_projected_ablation_table(
    outcomes: pd.DataFrame, final_traces: pd.DataFrame
) -> pd.DataFrame:
    outcome_metrics = (
        "aa",
        "la",
        "bwt",
        "fm",
        "train_wall_time_seconds",
        "peak_allocated_bytes",
    )
    trace_metrics = ("old_subspace_drift_norm", "full_vocab_kl")
    _require_columns(outcomes, ("method", "seed", *outcome_metrics))
    _require_columns(final_traces, ("method", "seed", "local_step", *trace_metrics))
    _reject_excluded(outcomes)
    _reject_excluded(final_traces)
    expected_axes = {
        (method, seed) for method in PROJECTED_ABLATION_METHODS for seed in TRACE_SEEDS
    }
    outcome_axes = set(
        (str(method), int(seed))
        for method, seed in outcomes[["method", "seed"]].itertuples(index=False)
    )
    trace_axes = set(
        (str(method), int(seed))
        for method, seed in final_traces[["method", "seed"]].itertuples(index=False)
    )
    if (
        outcome_axes != expected_axes
        or trace_axes != expected_axes
        or len(outcomes) != len(expected_axes)
        or len(final_traces) != len(expected_axes)
    ):
        raise ValueError("projected factorial cohort is incomplete or duplicated")
    merged = outcomes.merge(
        final_traces[["method", "seed", *trace_metrics]],
        on=["method", "seed"],
        validate="one_to_one",
    )
    rows: list[dict[str, Any]] = []
    for method in PROJECTED_ABLATION_METHODS:
        group = merged[merged["method"] == method]
        row: dict[str, Any] = {"method": method, "n_seeds": len(group)}
        for metric in (*outcome_metrics, *trace_metrics):
            values = group[metric].to_numpy(dtype=np.float64)
            if not np.isfinite(values).all():
                raise ValueError(f"projected factorial metric {metric} is non-finite")
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_std"] = float(values.std(ddof=1))
        rows.append(row)
    return pd.DataFrame(rows)
