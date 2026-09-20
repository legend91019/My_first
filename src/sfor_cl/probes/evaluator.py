import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class ProbeLogitAnchor:
    logits: tuple[Any, ...]
    targets: tuple[Any, ...]
    sample_lengths: tuple[tuple[int, ...], ...]
    sample_count: int
    answer_token_count: int


@dataclass(frozen=True, slots=True)
class ProbeEvaluation:
    full_vocab_kl: float
    loss: float
    diagnostic_accuracy: float
    invalid_count: int
    sample_count: int
    answer_token_count: int
    free_generation_exact_match: float | None = None


def _move_batch(batch: dict[str, Any], device: Any) -> dict[str, Any]:
    return {
        key: value.to(device) if hasattr(value, "to") else value
        for key, value in batch.items()
    }


def _answer_rows(logits: Any, labels: Any) -> tuple[Any, Any, tuple[int, ...]]:
    import torch

    if logits.ndim != 3 or labels.ndim != 2 or logits.shape[:2] != labels.shape:
        raise ValueError("probe logits and labels have incompatible shapes")
    shifted_logits = logits[:, :-1, :]
    shifted_labels = labels[:, 1:]
    mask = shifted_labels.ne(-100)
    lengths = tuple(int(value) for value in mask.sum(dim=1).tolist())
    if any(length <= 0 for length in lengths):
        raise ValueError("every probe sample must contain supervised answer tokens")
    selected_logits = shifted_logits[mask]
    selected_targets = shifted_labels[mask]
    if not torch.isfinite(selected_logits).all():
        raise FloatingPointError("probe logits must be finite")
    return selected_logits, selected_targets, lengths


def _forward_answer_rows(
    model: Any,
    batch: dict[str, Any],
    device: Any,
    feature_collector: Any | None = None,
) -> tuple[Any, Any, tuple[int, ...]]:
    moved = _move_batch(batch, device)
    if feature_collector is not None:
        feature_collector.set_attention_mask(
            moved["attention_mask"].new_zeros(moved["attention_mask"].shape)
        )
    try:
        outputs = model(
            input_ids=moved["input_ids"], attention_mask=moved["attention_mask"]
        )
    finally:
        if feature_collector is not None:
            feature_collector.set_attention_mask(None)
    return _answer_rows(outputs.logits, moved["labels"])


def _with_preserved_mode(model: Any) -> Any:
    class _Mode:
        was_training: bool

        def __enter__(self) -> None:
            self.was_training = bool(model.training)
            model.eval()

        def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
            model.train(self.was_training)

    return _Mode()


def capture_probe_anchor(
    model: Any,
    batches: Iterable[dict[str, Any]],
    *,
    device: Any,
    storage_dtype: Any | None = None,
    feature_collector: Any | None = None,
) -> ProbeLogitAnchor:
    import torch

    dtype = storage_dtype or torch.float16
    logits: list[Any] = []
    targets: list[Any] = []
    lengths: list[tuple[int, ...]] = []
    with _with_preserved_mode(model), torch.inference_mode():
        for batch in batches:
            selected, target, batch_lengths = _forward_answer_rows(
                model, batch, device, feature_collector
            )
            logits.append(selected.detach().to(device="cpu", dtype=dtype).contiguous())
            targets.append(target.detach().to(device="cpu").contiguous())
            lengths.append(batch_lengths)
    if not logits:
        raise ValueError("probe evaluator requires at least one batch")
    return ProbeLogitAnchor(
        logits=tuple(logits),
        targets=tuple(targets),
        sample_lengths=tuple(lengths),
        sample_count=sum(len(item) for item in lengths),
        answer_token_count=sum(int(item.numel()) for item in targets),
    )


def _split_paths(values: Any, lengths: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
    flat = values.tolist()
    paths: list[tuple[int, ...]] = []
    offset = 0
    for length in lengths:
        paths.append(tuple(int(item) for item in flat[offset : offset + length]))
        offset += length
    if offset != len(flat):
        raise ValueError("probe token paths do not match recorded sample lengths")
    return tuple(paths)


def evaluate_probe(
    model: Any,
    batches: Iterable[dict[str, Any]],
    anchor: ProbeLogitAnchor,
    *,
    device: Any,
    option_token_paths: tuple[tuple[int, ...], ...],
    free_generation_exact_match: float | None = None,
    feature_collector: Any | None = None,
) -> ProbeEvaluation:
    import torch
    import torch.nn.functional as functional

    if free_generation_exact_match is not None and not (
        0.0 <= free_generation_exact_match <= 1.0
    ):
        raise ValueError("free-generation exact match must be in [0, 1]")
    valid_paths = set(option_token_paths)
    kl_sum = 0.0
    loss_sum = 0.0
    token_count = 0
    correct = 0
    invalid = 0
    sample_count = 0
    observed_batches = 0
    with _with_preserved_mode(model), torch.inference_mode():
        for batch_index, batch in enumerate(batches):
            if batch_index >= len(anchor.logits):
                raise ValueError("probe batch count changed after anchor capture")
            current, targets, lengths = _forward_answer_rows(
                model, batch, device, feature_collector
            )
            reference = anchor.logits[batch_index]
            expected_targets = anchor.targets[batch_index]
            if lengths != anchor.sample_lengths[batch_index]:
                raise ValueError("probe sample boundaries changed after anchor capture")
            current_cpu = (
                current.detach().to(device="cpu", dtype=reference.dtype).float()
            )
            reference_cpu = reference.float()
            targets_cpu = targets.detach().to(device="cpu")
            if not torch.equal(targets_cpu, expected_targets):
                raise ValueError("probe targets changed after anchor capture")
            reference_log_probability = functional.log_softmax(reference_cpu, dim=-1)
            current_log_probability = functional.log_softmax(current_cpu, dim=-1)
            token_kl = (
                reference_log_probability.exp()
                * (reference_log_probability - current_log_probability)
            ).sum(dim=-1)
            kl_sum += float(token_kl.sum().item())
            loss_sum += float(
                functional.cross_entropy(
                    current_cpu, targets_cpu, reduction="sum"
                ).item()
            )
            token_count += int(targets_cpu.numel())
            predicted_paths = _split_paths(current_cpu.argmax(dim=-1), lengths)
            target_paths = _split_paths(targets_cpu, lengths)
            correct += sum(
                predicted == target
                for predicted, target in zip(predicted_paths, target_paths, strict=True)
            )
            invalid += sum(
                predicted not in valid_paths for predicted in predicted_paths
            )
            sample_count += len(lengths)
            observed_batches += 1
    if observed_batches != len(anchor.logits):
        raise ValueError("probe batch count changed after anchor capture")
    if sample_count != anchor.sample_count or token_count != anchor.answer_token_count:
        raise ValueError(
            "probe sample or answer-token count changed after anchor capture"
        )
    values = (kl_sum, loss_sum)
    if not all(math.isfinite(value) for value in values):
        raise FloatingPointError("probe metrics must be finite")
    return ProbeEvaluation(
        full_vocab_kl=max(kl_sum / token_count, 0.0),
        loss=loss_sum / token_count,
        diagnostic_accuracy=correct / sample_count,
        invalid_count=invalid,
        sample_count=sample_count,
        answer_token_count=token_count,
        free_generation_exact_match=free_generation_exact_match,
    )
