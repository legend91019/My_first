import numpy as np
import pandas as pd
import pytest
from PIL import Image

from sfor_cl.reporting.mechanism_trace import (
    MECHANISM_METHODS,
    OLORA_COMPONENT_METHODS,
    PROJECTED_ABLATION_METHODS,
    build_projected_ablation_table,
    compute_trace_correlations,
    render_mechanism_trace_panels,
    validate_trace_cohort,
)

SEEDS = (42, 2026, 38)


def _trace_frame() -> pd.DataFrame:
    rows = []
    for method_index, method in enumerate(MECHANISM_METHODS):
        for seed_index, seed in enumerate(SEEDS):
            for step in (0, 10, 20, 25):
                scale = 1.0 + method_index * 0.1 + seed_index * 0.01
                rows.append(
                    {
                        "method": method,
                        "seed": seed,
                        "local_step": step,
                        "relative_a_drift": step * 0.01 * scale,
                        "relative_b_drift": step * 0.008 * scale,
                        "effective_drift_norm": step * 0.02 * scale,
                        "old_subspace_drift_norm": step * 0.015 * scale,
                        "old_subspace_ratio": 0.0 if step == 0 else 0.4 + 0.001 * step,
                        "full_vocab_kl": step * 0.003 * scale,
                        "task1_loss_delta": step * 0.002 * scale,
                        "task1_accuracy_delta": -step * 0.0005 * scale,
                    }
                )
    return pd.DataFrame(rows)


def test_cohort_validation_requires_every_method_seed_and_shared_steps() -> None:
    frame = _trace_frame()

    validated = validate_trace_cohort(frame)
    assert len(validated) == 5 * 3 * 4

    with pytest.raises(ValueError, match="incomplete"):
        validate_trace_cohort(
            frame[~((frame["method"] == "sfor") & (frame["seed"] == 38))]
        )
    contaminated = frame.copy()
    contaminated.loc[0, "method"] = "bod_projected_lora"
    with pytest.raises(ValueError, match="excluded"):
        validate_trace_cohort(contaminated)


def test_correlations_are_computed_per_run_before_seed_aggregation() -> None:
    run_table, method_table = compute_trace_correlations(_trace_frame())

    assert len(run_table) == 15
    assert set(run_table["seed"]) == set(SEEDS)
    assert len(method_table) == 5
    assert np.allclose(run_table["drift_vs_kl_spearman"], 1.0)
    assert np.allclose(run_table["drift_vs_loss_spearman"], 1.0)
    assert np.isfinite(
        run_table[
            ["drift_vs_kl_step_controlled", "drift_vs_loss_step_controlled"]
        ].to_numpy()
    ).all()
    projected = method_table[method_table["method"] == "projected_lora"].iloc[0]
    expected = run_table[run_table["method"] == "projected_lora"][
        "drift_vs_kl_spearman"
    ].mean()
    assert projected["drift_vs_kl_spearman_mean"] == pytest.approx(expected)
    assert projected["n_seeds"] == 3


def test_component_trace_reporting_accepts_the_two_intermediate_methods() -> None:
    # Build a compact two-method fixture with the same required trace schema.
    rows = []
    for method in OLORA_COMPONENT_METHODS:
        for seed in SEEDS:
            for step in (0, 10, 20, 25):
                rows.append(
                    {
                        "method": method,
                        "seed": seed,
                        "local_step": step,
                        "relative_a_drift": step * 0.01,
                        "relative_b_drift": step * 0.008,
                        "effective_drift_norm": step * 0.02,
                        "old_subspace_drift_norm": step * 0.015,
                        "old_subspace_ratio": 0.4,
                        "full_vocab_kl": step * 0.003,
                        "task1_loss_delta": step * 0.002,
                        "task1_accuracy_delta": -step * 0.0005,
                    }
                )
    run_table, method_table = compute_trace_correlations(
        pd.DataFrame(rows), expected_methods=OLORA_COMPONENT_METHODS
    )
    assert len(run_table) == 6
    assert method_table["method"].tolist() == list(OLORA_COMPONENT_METHODS)


def test_four_panel_figure_is_nonblank_and_has_expected_dimensions(tmp_path) -> None:
    outputs = render_mechanism_trace_panels(
        _trace_frame(), tmp_path / "mechanism_trace_v1"
    )

    assert {path.suffix for path in outputs} == {".png", ".pdf"}
    png = next(path for path in outputs if path.suffix == ".png")
    with Image.open(png) as image:
        assert image.width >= 1200
        assert image.height >= 700
        pixels = np.asarray(image.convert("RGB"))
    assert pixels.std() > 5.0


def test_projected_factorial_table_requires_four_methods_and_three_seeds() -> None:
    outcomes = []
    traces = []
    for method_index, method in enumerate(PROJECTED_ABLATION_METHODS):
        for seed_index, seed in enumerate(SEEDS):
            outcomes.append(
                {
                    "method": method,
                    "seed": seed,
                    "aa": 0.80 + method_index * 0.001,
                    "la": 0.81,
                    "bwt": -0.01,
                    "fm": 0.011,
                    "train_wall_time_seconds": 100 + seed_index,
                    "peak_allocated_bytes": 1024 + method_index,
                }
            )
            traces.append(
                {
                    "method": method,
                    "seed": seed,
                    "local_step": 625,
                    "old_subspace_drift_norm": 0.2 + method_index * 0.01,
                    "full_vocab_kl": 0.03 + seed_index * 0.001,
                }
            )

    table = build_projected_ablation_table(pd.DataFrame(outcomes), pd.DataFrame(traces))
    assert table["method"].tolist() == list(PROJECTED_ABLATION_METHODS)
    assert set(table["n_seeds"]) == {3}
    assert "aa_mean" in table
    assert "old_subspace_drift_norm_mean" in table

    bad = pd.concat(
        [
            pd.DataFrame(outcomes),
            pd.DataFrame([{**outcomes[0], "method": "bod_projected_lora"}]),
        ],
        ignore_index=True,
    )
    with pytest.raises(ValueError, match="excluded"):
        build_projected_ablation_table(bad, pd.DataFrame(traces))
