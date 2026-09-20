from types import SimpleNamespace

import torch

from sfor_cl.config.schema import TaskConfig
from sfor_cl.training.runner import _evaluate_task


class _Batch(dict[str, torch.Tensor]):
    def to(self, device: torch.device) -> "_Batch":
        return _Batch({name: value.to(device) for name, value in self.items()})


class _Tokenizer:
    pad_token_id = 0
    eos_token_id = 99
    eos_token = "<eos>"

    _label_tokens = {
        "Company": [10],
        "Educational Institution": [11, 12],
    }

    def __call__(
        self,
        text: str | list[str],
        *,
        add_special_tokens: bool = True,
        return_tensors: str | None = None,
        padding: bool = False,
    ) -> dict[str, list[int]] | _Batch:
        del padding
        if isinstance(text, list):
            assert return_tensors == "pt"
            return _Batch(
                {
                    "input_ids": torch.tensor([[1, 2, 3]] * len(text)),
                    "attention_mask": torch.ones((len(text), 3), dtype=torch.long),
                }
            )
        if text.endswith(self.eos_token):
            label = text.removesuffix(self.eos_token)
            return {"input_ids": self._label_tokens[label] + [self.eos_token_id]}
        if text in self._label_tokens:
            return {"input_ids": list(self._label_tokens[text])}
        prefix = [1] if add_special_tokens else []
        return {"input_ids": prefix + [2, 3]}

    def batch_decode(
        self, generated: torch.Tensor, *, skip_special_tokens: bool
    ) -> list[str]:
        assert skip_special_tokens
        reverse = {tuple(value): label for label, value in self._label_tokens.items()}
        return [
            reverse.get(
                tuple(token for token in row.tolist() if token != self.eos_token_id),
                "unconstrained output",
            )
            for row in generated
        ]


class _Model:
    def __init__(self) -> None:
        self.training = True
        self.weight = torch.nn.Parameter(torch.zeros(()))
        self.used_constraint = False

    def get_input_embeddings(self) -> SimpleNamespace:
        return SimpleNamespace(weight=self.weight)

    def eval(self) -> None:
        self.training = False

    def train(self) -> None:
        self.training = True

    def generate(self, **kwargs: object) -> torch.Tensor:
        input_ids = kwargs["input_ids"]
        assert isinstance(input_ids, torch.Tensor)
        callback = kwargs.get("prefix_allowed_tokens_fn")
        if callback is None:
            return torch.cat(
                (input_ids, torch.full((input_ids.shape[0], 1), 77)), dim=1
            )
        self.used_constraint = True
        current = input_ids.clone()
        finished = [False] * input_ids.shape[0]
        for _ in range(4):
            next_tokens = []
            for batch_id, row in enumerate(current):
                allowed = callback(batch_id, row)
                if finished[batch_id]:
                    token = _Tokenizer.eos_token_id
                elif batch_id == 0:
                    token = min(allowed)
                else:
                    token = max(allowed)
                next_tokens.append(token)
                finished[batch_id] = token == _Tokenizer.eos_token_id
            current = torch.cat(
                (current, torch.tensor(next_tokens, dtype=torch.long)[:, None]), dim=1
            )
            if all(finished):
                break
        return current


def test_manifest_option_constrained_generation_never_emits_free_text() -> None:
    model = _Model()
    task = TaskConfig(
        name="dbpedia",
        metric="class_accuracy",
        train_samples=1,
        test_samples=2,
        labels=("Company", "Educational Institution"),
    )

    score, records, failures = _evaluate_task(
        model,
        _Tokenizer(),
        task,
        [
            {"sentence": "Short label", "label": "Company"},
            {
                "sentence": "Long label",
                "label": "Educational Institution",
            },
        ],
        max_new_tokens=50,
        batch_size=2,
        decoding="manifest_option_constrained_greedy",
    )

    assert model.used_constraint
    assert score == 1.0
    assert failures == 0
    assert [record["prediction"] for record in records] == [
        "Company",
        "Educational Institution",
    ]
    assert all(record["illegal_label"] is False for record in records)
