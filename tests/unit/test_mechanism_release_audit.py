from scripts.audit_mechanism_trace_v1 import audit_new_experiment_cells


def test_audit_requires_exact_24_cells_and_one_shared_protocol() -> None:
    report = audit_new_experiment_cells()

    assert report["cell_count"] == 24
    assert report["mechanism_cells"] == 15
    assert report["ablation_cells"] == 6
    assert report["olora_ablation_cells"] == 3
    assert len(report["shared_protocol_hashes"]) == 1
    assert report["mechanism_max_tasks"] == [2]
    assert report["ablation_max_tasks"] == [None]
    assert report["olora_ablation_max_tasks"] == [None]
    assert report["paper_excluded_methods_present"] == []
    assert report["unique_cell_ids"] == 24
    assert report["behavior_signatures"]["projected_lora"] == {
        "protects_b": False,
        "projects_a": True,
        "applies_wrp": False,
        "bsr_effective_weight": 1.0,
    }
    assert report["behavior_signatures"]["projected_lora_wrp"] == {
        "protects_b": False,
        "projects_a": True,
        "applies_wrp": True,
        "bsr_effective_weight": 1.0,
    }
    assert report["behavior_signatures"]["projected_lora_freeze_b"] == {
        "protects_b": True,
        "projects_a": True,
        "applies_wrp": False,
        "bsr_effective_weight": 1.0,
    }
