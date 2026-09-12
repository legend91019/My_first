"""Aggregate and plot a saved Qwen3-8B mechanism-trace family.

The command operates on externally synchronized evidence. It never downloads
models, runs training, or reconstructs missing trace points.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SEEDS = (38, 42, 2026)
STEPS = tuple(range(0, 621, 10)) + (625,)
FAMILIES = {
    "sfor": {
        "methods": (
            "projected_lora",
            "projected_lora_wrp",
            "projected_lora_freeze_b",
            "sfor",
        ),
        "metrics": (
            "a_drift_norm",
            "b_drift_norm",
            "effective_drift_norm",
            "old_subspace_drift_norm",
            "full_vocab_kl",
        ),
        "labels": {
            "projected_lora": "Projected LoRA",
            "projected_lora_wrp": "Projected LoRA + WRP",
            "projected_lora_freeze_b": "Projected LoRA + Freeze-B",
            "sfor": "SFOR",
        },
    },
    "olora": {
        "methods": ("olora", "olora_hard_only", "olora_effective_only", "bod_olora"),
        "metrics": (
            "effective_drift_norm",
            "old_subspace_drift_norm",
            "old_subspace_ratio",
            "full_vocab_kl",
        ),
        "labels": {
            "olora": "O-LoRA",
            "olora_hard_only": "O-LoRA + hard protection",
            "olora_effective_only": "O-LoRA + effective-update loss",
            "bod_olora": "O-LoRA + BSR",
        },
    },
}


def load_family(
    family: str, raw_root: Path, layers_root: Path
) -> tuple[pd.DataFrame, dict[str, str]]:
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}; choose sfor or olora")
    methods = FAMILIES[family]["methods"]
    metrics = FAMILIES[family]["metrics"]
    names = {f"{method}_seed{seed}.parquet" for method in methods for seed in SEEDS}
    raw_paths = sorted(raw_root.glob("*.parquet"))
    if {path.name for path in raw_paths} != names:
        raise ValueError("raw root does not contain exactly the expected family files")
    layer_names = {path.name for path in layers_root.glob("*.parquet")}
    if layer_names != names:
        raise ValueError("layers root does not mirror the expected family files")
    frames = []
    hashes = {}
    for path in raw_paths:
        frame = pd.read_parquet(path)
        required = {"method", "seed", "local_step", "probe_manifest_hash", *metrics}
        missing = sorted(required - set(frame.columns))
        if missing:
            raise ValueError(f"{path.name}: missing columns {missing}")
        if len(frame) != 64 or tuple(frame["local_step"].astype(int)) != STEPS:
            raise ValueError(f"{path.name}: expected ordered 64-point trace")
        if not np.isfinite(frame[list(metrics)].to_numpy(dtype=float)).all():
            raise ValueError(f"{path.name}: non-finite metric")
        frame_hashes = frame["probe_manifest_hash"].dropna().astype(str).unique()
        if len(frame_hashes) != 1 or not frame_hashes[0]:
            raise ValueError(f"{path.name}: probe_manifest_hash must be constant")
        frames.append(
            frame[
                ["method", "seed", "local_step", "probe_manifest_hash", *metrics]
            ].copy()
        )
        hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        hashes[str(layers_root / path.name)] = hashlib.sha256(
            (layers_root / path.name).read_bytes()
        ).hexdigest()
    result = pd.concat(frames, ignore_index=True)
    if set(zip(result["method"], result["seed"].astype(int), strict=True)) != {
        (m, s) for m in methods for s in SEEDS
    }:
        raise ValueError("incomplete method/seed coverage")
    probe_hashes = result["probe_manifest_hash"].astype(str).unique()
    if len(probe_hashes) != 1:
        raise ValueError("mixed probe_manifest_hash values across family")
    return result, hashes


def _plot(
    ax: plt.Axes,
    table: pd.DataFrame,
    method: str,
    metric: str,
    label: str,
    color: str,
    log: bool = False,
    linestyle: str = "-",
    scale: float = 1.0,
) -> None:
    selected = table[table.method == method]
    x = selected.step.to_numpy()
    mean = selected[f"{metric}_mean"].to_numpy() * scale
    std = selected[f"{metric}_std"].fillna(0).to_numpy() * scale
    if log:
        mean = np.where(mean > 0, mean, np.nan)
        lo = np.where(mean - std > 0, mean - std, np.nan)
        hi = np.where(mean + std > 0, mean + std, np.nan)
    else:
        lo, hi = mean - std, mean + std
    ax.plot(
        x,
        mean,
        label=label,
        color=color,
        linewidth=1.7,
        linestyle=linestyle,
        marker="o",
        markersize=2.5,
        markevery=8,
    )
    ax.fill_between(x, lo, hi, color=color, alpha=0.12, linewidth=0)


def plot_family(family: str, frame: pd.DataFrame, output_root: Path) -> dict[str, str]:
    methods = FAMILIES[family]["methods"]
    labels = FAMILIES[family]["labels"]
    metrics = FAMILIES[family]["metrics"]
    table = (
        frame.groupby(["method", "local_step"], sort=True)[list(metrics)]
        .agg(["mean", "std"])
        .reset_index()
    )
    table.columns = [
        "method",
        "step",
        *[f"{metric}_{stat}" for metric in metrics for stat in ("mean", "std")],
    ]
    endpoint = table[table.step == 625].copy()
    output_root.mkdir(parents=True, exist_ok=True)
    aggregate = output_root / f"{family}_family_aggregate.csv"
    endpoint_path = output_root / f"{family}_family_endpoints.csv"
    table.to_csv(aggregate, index=False)
    endpoint.to_csv(endpoint_path, index=False)
    colors = ["#767676", "#E28E2C", "#1A6FC4", "#7B61A8"]
    fig, axes = plt.subplots(2, 2, figsize=(7.35, 5.9))
    if family == "sfor":
        panels = (
            (
                "effective_drift_norm",
                "Total effective-update drift",
                r"$D_{\mathrm{eff}}$",
                False,
            ),
            (
                "old_subspace_drift_norm",
                "Historical-subspace drift",
                r"$D_{\mathrm{old}}$",
                True,
            ),
            (
                "full_vocab_kl",
                "Old-task functional drift",
                "Full-vocabulary answer-token KL",
                True,
            ),
        )
        for method, color in zip(methods, colors, strict=True):
            _plot(axes[0, 0], table, method, "a_drift_norm", labels[method], color)
            _plot(
                axes[0, 0],
                table,
                method,
                "b_drift_norm",
                "_nolegend_",
                color,
                linestyle=":",
            )
        axes[0, 0].set_title("Factor drift (A solid, B dotted)")
        axes[0, 0].set_ylabel("RSS Frobenius norm")
        axes[0, 0].set_ylim(bottom=0)
        plot_axes = axes.ravel()[1:]
    else:
        panels = (
            (
                "effective_drift_norm",
                "Total effective-update drift",
                r"$D_{\mathrm{eff}}$",
                False,
            ),
            (
                "old_subspace_drift_norm",
                "Historical-subspace drift",
                r"$D_{\mathrm{old}}$",
                True,
            ),
            (
                "old_subspace_ratio",
                "Historical share of effective drift",
                r"$100D_{\mathrm{old}}/D_{\mathrm{eff}}$ (%)",
                True,
            ),
            (
                "full_vocab_kl",
                "Old-task functional drift",
                "Full-vocabulary answer-token KL",
                True,
            ),
        )
        plot_axes = axes.ravel()
    for ax, (metric, title, ylabel, log) in zip(plot_axes, panels, strict=True):
        for method, color in zip(methods, colors, strict=True):
            scale = (
                100.0 if family == "olora" and metric == "old_subspace_ratio" else 1.0
            )
            _plot(
                ax,
                table,
                method,
                metric,
                labels[method],
                color,
                log,
                linestyle="-" if method == methods[0] else "--",
                scale=scale,
            )
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Task-2 optimizer step")
        ax.set_xlim(0, 650)
        ax.set_xticks([0, 100, 200, 300, 400, 500, 625])
        if log:
            ax.set_yscale("log")
        ax.grid(axis="y", color="#D8D8D8", linewidth=0.55)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="lower center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 0.01),
    )
    fig.subplots_adjust(
        left=0.12, right=0.98, top=0.95, bottom=0.18, hspace=0.43, wspace=0.34
    )
    pdf, png = (
        output_root / f"{family}_family_task2.pdf",
        output_root / f"{family}_family_task2.png",
    )
    fig.savefig(pdf, bbox_inches="tight")
    fig.savefig(png, dpi=450, bbox_inches="tight")
    plt.close(fig)
    validation = {
        "family": family,
        "methods": list(methods),
        "seeds": list(SEEDS),
        "cells": int(frame[["method", "seed"]].drop_duplicates().shape[0]),
        "raw_rows": int(len(frame)),
        "trace_points_per_cell": 64,
        "steps": list(STEPS),
        "outputs": {
            "aggregate": str(aggregate),
            "endpoints": str(endpoint_path),
            "pdf": str(pdf),
            "png": str(png),
        },
    }
    validation_path = output_root / f"{family}_family_validation.json"
    validation_path.write_text(json.dumps(validation, indent=2), encoding="utf-8")
    return {"pdf": str(pdf), "png": str(png), "validation": str(validation_path)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=tuple(FAMILIES), required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--layers-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    frame, hashes = load_family(args.family, args.raw_root, args.layers_root)
    outputs = plot_family(args.family, frame, args.output_root)
    payload = {"source_sha256": hashes, **outputs}
    (args.output_root / f"{args.family}_family_validation.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
