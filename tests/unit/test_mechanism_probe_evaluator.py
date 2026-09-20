from types import SimpleNamespace

import pytest
import torch

from sfor_cl.probes.evaluator import capture_probe_anchor, evaluate_probe
from sfor_cl.subspaces.features import HistoricalFeatureCollector


class _TableModel(torch.nn.Module):
    def __init__(self, logits: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("table", logits.clone())

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        batch = input_ids.shape[0]
        return SimpleNamespace(logits=self.table[:batch].clone())


class _HookedTableModel(_TableModel):
    def __init__(self, logits: torch.Tensor) -> None:
        super().__init__(logits)
        self.projection = torch.nn.Linear(3, 3, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        hidden = torch.nn.functional.one_hot(input_ids % 3, num_classes=3).float()
        self.projection(hidden)
        return super().forward(input_ids, attention_mask)


def _batch() -> dict[str, torch.Tensor]:
    return {
        "input_ids": torch.tensor([[1, 2, 3, 4], [1, 5, 6, 0]]),
        "attention_mask": torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0]]),
        "labels": torch.tensor([[-100, -100, 3, 4], [-100, 5, 6, -100]]),
    }


def _perfect_logits() -> torch.Tensor:
    logits = torch.full((2, 4, 8), -4.0)
    logits[0, 1, 3] = 5.0
    logits[0, 2, 4] = 5.0
    logits[1, 0, 5] = 5.0
    logits[1, 1, 6] = 5.0
    return logits


def test_identical_model_has_zero_kl_and_perfect_diagnostic_accuracy() -> None:
    batches = [_batch()]
    model = _TableModel(_perfect_logits())
    anchor = capture_probe_anchor(model, batches, device=torch.device("cpu"))

    result = evaluate_probe(
        model,
        batches,
        anchor,
        device=torch.device("cpu"),
        option_token_paths=((3, 4), (5, 6)),
    )

    assert anchor.logits[0].device.type == "cpu"
    assert result.full_vocab_kl == pytest.approx(0.0, abs=1e-8)
    assert result.loss < 0.01
    assert result.diagnostic_accuracy == 1.0
    assert result.invalid_count == 0
    assert result.sample_count == 2
    assert result.answer_token_count == 4


def test_perturbed_model_has_positive_finite_kl_loss_and_invalid_path() -> None:
    batches = [_batch()]
    anchor_model = _TableModel(_perfect_logits())
    anchor = capture_probe_anchor(anchor_model, batches, device=torch.device("cpu"))
    perturbed = _perfect_logits()
    perturbed[0, 1, :] = -2.0
    perturbed[0, 1, 7] = 6.0
    model = _TableModel(perturbed)

    result = evaluate_probe(
        model,
        batches,
        anchor,
        device=torch.device("cpu"),
        option_token_paths=((3, 4), (5, 6)),
        free_generation_exact_match=0.75,
    )

    assert result.full_vocab_kl > 0.0
    assert torch.isfinite(torch.tensor(result.full_vocab_kl))
    assert result.loss > 0.01
    assert result.diagnostic_accuracy == 0.5
    assert result.invalid_count == 1
    assert result.free_generation_exact_match == 0.75


def test_probe_alignment_changes_are_rejected() -> None:
    batches = [_batch()]
    model = _TableModel(_perfect_logits())
    anchor = capture_probe_anchor(model, batches, device=torch.device("cpu"))
    changed = _batch()
    changed["labels"] = changed["labels"].clone()
    changed["labels"][0, 2] = 2

    with pytest.raises(ValueError, match="targets changed"):
        evaluate_probe(
            model,
            [changed],
            anchor,
            device=torch.device("cpu"),
            option_token_paths=((3, 4), (5, 6)),
        )


def test_probe_forwards_do_not_pollute_active_historical_collector() -> None:
    batch = _batch()
    batches = [batch]
    model = _HookedTableModel(_perfect_logits())
    collector = HistoricalFeatureCollector(sample_budget_per_layer=8)
    collector.attach([SimpleNamespace(name="projection", layer=model.projection)])

    anchor = capture_probe_anchor(
        model,
        batches,
        device=torch.device("cpu"),
        feature_collector=collector,
    )
    result = evaluate_probe(
        model,
        batches,
        anchor,
        device=torch.device("cpu"),
        option_token_paths=((3, 4), (5, 6)),
        feature_collector=collector,
    )

    assert result.full_vocab_kl == pytest.approx(0.0, abs=1e-8)
    assert collector.samples["projection"] == []
    assert len(collector._hooks) == 1

    collector.set_attention_mask(batch["attention_mask"])
    model(batch["input_ids"], batch["attention_mask"])
    collector.set_attention_mask(None)
    assert collector.samples["projection"]
