"""GPU execution for the adapted zero-shot MMLU evaluation."""

import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

from sfor_cl.evaluation.mmlu import (
    MMLUExample,
    canonical_mmlu_prompt,
    infer_lora_rank,
)


_OPTION_LETTERS = ("A", "B", "C", "D")


def option_token_ids(tokenizer: Any) -> tuple[int, int, int, int]:
    """Return the one-token Qwen continuations for `` A`` through `` D``."""

    values: list[int] = []
    for letter in _OPTION_LETTERS:
        encoded = tokenizer(f" {letter}", add_special_tokens=False)
        token_ids = encoded["input_ids"]
        if len(token_ids) != 1:
            raise ValueError(
                f"conditional MMLU option {letter!r} is not one token: {token_ids}"
            )
        values.append(int(token_ids[0]))
    if len(set(values)) != 4:
        raise ValueError("MMLU option token ids are not distinct")
    return values[0], values[1], values[2], values[3]


def effective_lora_alpha(
    *, initial_rank: int, initial_alpha: int, actual_rank: int
) -> int:
    """Preserve PEFT's initial ``alpha / rank`` scaling after rank growth."""

    if min(initial_rank, initial_alpha, actual_rank) <= 0:
        raise ValueError("LoRA rank and alpha must be positive")
    numerator = initial_alpha * actual_rank
    if numerator % initial_rank:
        raise ValueError("effective LoRA alpha is not integral")
    return numerator // initial_rank


def load_qwen3_8b(
    model_path: Path, adapter_path: Path | None = None
) -> tuple[Any, Any, dict[str, object]]:
    """Load the frozen Qwen3-8B Base and, optionally, a final CL adapter."""

    try:
        import torch
        from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
        from safetensors import safe_open
        from safetensors.torch import load_file
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("MMLU model dependencies are not installed") from exc

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        low_cpu_mem_usage=True,
    )
    load_audit: dict[str, object] = {
        "adapter": None,
        "effective_rank": 0,
        "effective_alpha": 0,
        "scaling": 0.0,
    }
    if adapter_path is not None:
        config_path = adapter_path / "adapter_config.json"
        weights_path = adapter_path / "adapter_model.safetensors"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        with safe_open(weights_path, framework="pt", device="cpu") as handle:
            shapes = {key: tuple(handle.get_slice(key).get_shape()) for key in handle.keys()}
        actual_rank = infer_lora_rank(shapes)
        if bool(config.get("use_rslora", False)):
            raise ValueError("MMLU adapter loader does not support RS-LoRA scaling")
        initial_rank = int(config["r"])
        initial_alpha = int(config["lora_alpha"])
        actual_alpha = effective_lora_alpha(
            initial_rank=initial_rank,
            initial_alpha=initial_alpha,
            actual_rank=actual_rank,
        )
        peft_config = LoraConfig(
            r=actual_rank,
            lora_alpha=actual_alpha,
            lora_dropout=float(config.get("lora_dropout", 0.0)),
            target_modules=list(config["target_modules"]),
            bias=str(config.get("bias", "none")),
            task_type=str(config.get("task_type", "CAUSAL_LM")),
            inference_mode=True,
        )
        model = get_peft_model(model, peft_config)
        state = load_file(weights_path, device="cpu")
        result = set_peft_model_state_dict(model, state, adapter_name="default")
        missing_lora = [key for key in result.missing_keys if "lora_" in key]
        if missing_lora or result.unexpected_keys:
            raise RuntimeError(
                "adapter state mismatch: "
                f"missing_lora={missing_lora[:5]}, unexpected={result.unexpected_keys[:5]}"
            )
        load_audit = {
            "adapter": str(adapter_path),
            "configured_rank": initial_rank,
            "effective_rank": actual_rank,
            "configured_alpha": initial_alpha,
            "effective_alpha": actual_alpha,
            "scaling": initial_alpha / initial_rank,
            "tensor_count": len(state),
        }
        del state
    model.eval()
    model.requires_grad_(False)
    return model, tokenizer, load_audit


def evaluate_mmlu_model(
    model: Any,
    tokenizer: Any,
    examples: Sequence[MMLUExample],
    *,
    batch_size: int,
    predictions_path: Path,
) -> dict[str, object]:
    """Evaluate all examples and atomically write auditable predictions."""

    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for MMLU evaluation") from exc
    if batch_size <= 0:
        raise ValueError("MMLU batch size must be positive")
    candidate_ids = option_token_ids(tokenizer)
    device = next(model.parameters()).device
    temporary = predictions_path.with_suffix(predictions_path.suffix + ".tmp")
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    subject_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    correct_total = 0
    started = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)
    with temporary.open("w", encoding="utf-8", newline="\n") as output:
        with torch.inference_mode():
            for offset in range(0, len(examples), batch_size):
                batch = examples[offset : offset + batch_size]
                prompts = [
                    canonical_mmlu_prompt(item.subject, item.question, item.choices)
                    for item in batch
                ]
                encoded = tokenizer(
                    prompts,
                    add_special_tokens=True,
                    padding=True,
                    return_tensors="pt",
                )
                encoded = {key: value.to(device) for key, value in encoded.items()}
                result = model(**encoded, use_cache=False)
                last_logits = result.logits[:, -1, :].float()
                option_logits = last_logits[:, list(candidate_ids)]
                normalizer = torch.logsumexp(last_logits, dim=-1, keepdim=True)
                option_logprobs = option_logits - normalizer
                selected = option_logits.argmax(dim=-1).tolist()
                scores = option_logprobs.cpu().tolist()
                for index, item in enumerate(batch):
                    predicted = _OPTION_LETTERS[int(selected[index])]
                    is_correct = predicted == item.answer
                    correct_total += int(is_correct)
                    subject_counts[item.subject][0] += int(is_correct)
                    subject_counts[item.subject][1] += 1
                    output.write(
                        json.dumps(
                            {
                                "index": offset + index,
                                "subject": item.subject,
                                "gold": item.answer,
                                "prediction": predicted,
                                "correct": is_correct,
                                "option_logprobs": dict(zip(_OPTION_LETTERS, scores[index])),
                            },
                            sort_keys=True,
                        )
                        + "\n"
                    )
                del result, last_logits, option_logits, normalizer, option_logprobs
    os.replace(temporary, predictions_path)
    elapsed = time.perf_counter() - started
    subject_metrics = {
        subject: {
            "correct": values[0],
            "total": values[1],
            "accuracy": values[0] / values[1],
        }
        for subject, values in sorted(subject_counts.items())
    }
    macro_accuracy = sum(
        float(values["accuracy"]) for values in subject_metrics.values()
    ) / len(subject_metrics)
    peak_bytes = (
        int(torch.cuda.max_memory_allocated(device)) if torch.cuda.is_available() else 0
    )
    return {
        "correct": correct_total,
        "total": len(examples),
        "micro_accuracy": correct_total / len(examples),
        "macro_subject_accuracy": macro_accuracy,
        "subjects": subject_metrics,
        "wall_time_seconds": elapsed,
        "peak_allocated_bytes": peak_bytes,
        "batch_size": batch_size,
        "candidate_token_ids": dict(zip(_OPTION_LETTERS, candidate_ids)),
    }
