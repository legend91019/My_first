import torch

from sfor_cl.training.runner import causal_lm_loss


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
