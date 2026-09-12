import numpy as np
import pandas as pd

from scripts.plot_mechanism_family import STEPS, load_family, plot_family


def test_sfor_family_plot_validates_all_cells_and_writes_outputs(tmp_path):
    raw = tmp_path / "raw"
    layers = tmp_path / "layers"
    raw.mkdir()
    layers.mkdir()
    methods = (
        "projected_lora",
        "projected_lora_wrp",
        "projected_lora_freeze_b",
        "sfor",
    )
    for method in methods:
        for seed in (38, 42, 2026):
            frame = pd.DataFrame(
                {
                    "method": [method] * 64,
                    "seed": [seed] * 64,
                    "local_step": list(STEPS),
                    "probe_manifest_hash": ["shared"] * 64,
                    "a_drift_norm": np.linspace(0, 0.5, 64),
                    "b_drift_norm": np.linspace(0, 0.25, 64),
                    "effective_drift_norm": np.linspace(0, 1, 64),
                    "old_subspace_drift_norm": np.linspace(0, 0.1, 64),
                    "old_subspace_ratio": np.linspace(0, 0.1, 64),
                    "full_vocab_kl": np.linspace(0.001, 0.002, 64),
                }
            )
            name = f"{method}_seed{seed}.parquet"
            frame.to_parquet(raw / name)
            frame.to_parquet(layers / name)
    frame, hashes = load_family("sfor", raw, layers)
    assert len(frame) == 12 * 64
    assert len(hashes) == 24
    plot_family("sfor", frame, tmp_path / "outputs")
    assert all(
        (tmp_path / "outputs" / f"sfor_family_{suffix}").is_file()
        for suffix in (
            "aggregate.csv",
            "endpoints.csv",
            "task2.pdf",
            "task2.png",
            "validation.json",
        )
    )
    aggregate = pd.read_csv(tmp_path / "outputs" / "sfor_family_aggregate.csv")
    assert "a_drift_norm_mean" in aggregate.columns
    assert "b_drift_norm_mean" in aggregate.columns


def test_plot_rejects_legacy_method_file(tmp_path):
    raw = tmp_path / "raw"
    layers = tmp_path / "layers"
    raw.mkdir()
    layers.mkdir()
    pd.DataFrame({"method": ["olora_bsr"], "seed": [42], "local_step": [0]}).to_parquet(
        raw / "olora_bsr_seed42.parquet"
    )
    try:
        load_family("sfor", raw, layers)
    except ValueError as exc:
        assert "exactly the expected family files" in str(exc)
    else:
        raise AssertionError("legacy method must be rejected")


def test_plot_rejects_mixed_probe_manifests(tmp_path):
    raw = tmp_path / "raw"
    layers = tmp_path / "layers"
    raw.mkdir()
    layers.mkdir()
    methods = (
        "projected_lora",
        "projected_lora_wrp",
        "projected_lora_freeze_b",
        "sfor",
    )
    for method in methods:
        for seed in (38, 42, 2026):
            frame = pd.DataFrame(
                {
                    "method": [method] * 64,
                    "seed": [seed] * 64,
                    "local_step": list(STEPS),
                    "probe_manifest_hash": [
                        "other" if (method, seed) == ("sfor", 42) else "shared"
                    ]
                    * 64,
                    "a_drift_norm": np.linspace(0, 0.5, 64),
                    "b_drift_norm": np.linspace(0, 0.25, 64),
                    "effective_drift_norm": np.linspace(0, 1, 64),
                    "old_subspace_drift_norm": np.linspace(0, 0.1, 64),
                    "old_subspace_ratio": np.linspace(0, 0.1, 64),
                    "full_vocab_kl": np.linspace(0.001, 0.002, 64),
                }
            )
            name = f"{method}_seed{seed}.parquet"
            frame.to_parquet(raw / name)
            frame.to_parquet(layers / name)
    try:
        load_family("sfor", raw, layers)
    except ValueError as exc:
        assert "probe_manifest_hash" in str(exc)
    else:
        raise AssertionError("mixed probe manifests must be rejected")
