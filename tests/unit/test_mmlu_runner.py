import pytest

from sfor_cl.evaluation.mmlu_runner import (
    effective_lora_alpha,
    option_token_ids,
)


class _Tokenizer:
    def __call__(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        values = {" A": [11], " B": [12], " C": [13], " D": [14]}
        return {"input_ids": values[text]}


def test_option_letters_must_be_single_deterministic_tokens():
    assert option_token_ids(_Tokenizer()) == (11, 12, 13, 14)


def test_effective_alpha_preserves_olora_initial_scaling_after_rank_growth():
    assert effective_lora_alpha(initial_rank=8, initial_alpha=32, actual_rank=32) == 128
    assert effective_lora_alpha(initial_rank=8, initial_alpha=32, actual_rank=8) == 32


def test_effective_alpha_rejects_non_integral_scaling():
    with pytest.raises(ValueError, match="integral"):
        effective_lora_alpha(initial_rank=3, initial_alpha=2, actual_rank=8)
