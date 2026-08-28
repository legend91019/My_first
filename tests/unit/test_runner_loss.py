import torch

from sfor_cl.config.presets import compose_paper_config
from sfor_cl.training.runner import (
    _mechanism_trace_enabled,
    causal_lm_loss,
    model_requires_cuda_move,
)


def test_causal_lm_loss_matches_transformers_shifted_cross_entropy() -> None:
    logits = torch.tensor(
        [[[1.0, 2.0, 0.0], [0.0, 1.0, 2.0], [2.0, 0.0, 1.0]]],
        requires_grad=True,
    )
    labels = torch.tensor([[-100, 2, 1]])

    actual = causal_lm_loss(logits, labels, vocab_size=3)
    expected = torch.nn.functional.cross_entropy(
        logits[..., :-1, :].reshape(-1, 3),
        labels[..., 1:].reshape(-1),
        ignore_index=-100,
    )

    torch.testing.assert_close(actual, expected)


def test_model_requires_cuda_move_is_false_when_first_parameter_is_on_cuda() -> None:
    class _Model:
        def parameters(self):
            return iter((type("Parameter", (), {"device": torch.device("cuda")})(),))

    assert model_requires_cuda_move(_Model()) is False


def test_sfor_family_trace_variant_enables_mechanism_trace() -> None:
    config = compose_paper_config(
        ["experiment.variant=sfor_family_trace_v1"]
    )

    assert _mechanism_trace_enabled(config) is True
