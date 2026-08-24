from dataclasses import replace

import pytest
import torch

from sfor_cl.config.schema import MethodConfig, RootConfig
from sfor_cl.config.validate import ConfigError, validate_config
from sfor_cl.methods.provenance import BOD_BSR_PROVENANCE
from sfor_cl.methods.registry import create_method
from sfor_cl.training.runner import (
    _effective_bsr_loss_components,
    _optimizer_state_bytes,
    requires_feature_collector,
)


@pytest.mark.parametrize("name", ["bod_projected_lora", "bod_olora"])
def test_bod_methods_are_registered_and_use_frozen_defaults(name: str) -> None:
    method = MethodConfig(name=name)

    strategy = create_method(name, method)

    assert strategy.lambda_eff == pytest.approx(1.0)
    assert strategy.wide_max_k == 64
    assert requires_feature_collector(name)


@pytest.mark.parametrize(
    ("name", "label"),
    [
        ("bod_projected_lora", "Projected LoRA+BSR"),
        ("bod_olora", "O-LoRA+BSR"),
    ],
)
def test_bod_method_provenance_has_unambiguous_extension_labels(
    name: str, label: str
) -> None:
    assert BOD_BSR_PROVENANCE[name].label == label
    assert BOD_BSR_PROVENANCE[name].adaptation == "bod_bsr_v1_extension"


def test_bod_olora_is_marked_as_legacy_projected_variant() -> None:
    assert BOD_BSR_PROVENANCE["bod_olora"].legacy is True


@pytest.mark.parametrize(
    "method",
    [
        MethodConfig(name="bod_projected_lora", bsr_effective_weight=-0.1),
        MethodConfig(name="bod_olora", bsr_effective_weight=float("nan")),
        MethodConfig(name="bod_olora", max_k=20, bsr_wide_max_k=20),
    ],
)
def test_bod_method_config_rejects_invalid_regularizer_contract(
    method: MethodConfig,
) -> None:
    with pytest.raises(ConfigError, match="BSR"):
        validate_config(replace(RootConfig(), method=method))


def test_effective_bsr_loss_components_average_accumulated_batches() -> None:
    method_data = {
        "effective_bsr_loss": {
            "weighted_sum": 0.6,
            "raw_sum": 3.0,
            "count": 3,
        }
    }

    assert _effective_bsr_loss_components(method_data) == {
        "bsr_effective_weighted": pytest.approx(0.2),
        "bsr_effective_raw": pytest.approx(1.0),
    }


def test_optimizer_state_bytes_counts_only_optimizer_tensor_state() -> None:
    parameter = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    optimizer = torch.optim.AdamW([parameter], lr=0.1)
    parameter.sum().backward()
    optimizer.step()

    expected = sum(
        value.numel() * value.element_size()
        for state in optimizer.state.values()
        for value in state.values()
        if isinstance(value, torch.Tensor)
    )

    assert _optimizer_state_bytes(optimizer) == expected
