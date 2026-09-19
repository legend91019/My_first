import json
import math
import os
import random
import time
from collections.abc import Iterable, Iterator
from dataclasses import asdict
from itertools import islice
from pathlib import Path
from typing import Any

import numpy as np

from sfor_cl.config.schema import RootConfig, TaskConfig
from sfor_cl.data.formatters import (
    FormattedExample,
    format_task,
    tokenize_official_prompt,
)
from sfor_cl.data.official import (
    OFFICIAL_BENCHMARK_V3,
    OFFICIAL_BENCHMARKS,
    OFFICIAL_DATA_ROOT,
    OFFICIAL_PROMPT_QWEN_ENHANCED,
    OFFICIAL_TASK_SPECS,
    load_official_rows,
    verify_official_asset,
)
from sfor_cl.evaluation.evaluator import write_predictions, write_score_matrix
from sfor_cl.evaluation.metrics import class_accuracy, official_exact_match, rouge_l_f1
from sfor_cl.evaluation.parsers import (
    parse_choice,
    parse_class_label,
    parse_exact_class_label,
    parse_numeric_answer,
)
from sfor_cl.methods.cl_lora import answer_token_hidden_mse
from sfor_cl.methods.ewc import EwcState
from sfor_cl.methods.lwf import masked_token_kl, teacher_forward
from sfor_cl.methods.provenance import METHOD_PROVENANCE
from sfor_cl.methods.registry import create_method
from sfor_cl.models.adapters import iter_peft_lora_handles
from sfor_cl.models.factory import load_model_and_tokenizer
from sfor_cl.probes.anchors import LayerInputCollector
from sfor_cl.probes.dataset import ProbeAssetManifest, select_stratified_probe
from sfor_cl.probes.recorder import ProbeRecorder
from sfor_cl.runtime.data_integrity import verify_dataset_content
from sfor_cl.runtime.manifest import RunStore, stable_run_id
from sfor_cl.runtime.validation_selection import (
    require_main_selection,
    validation_indices,
    validation_split_metadata,
)
from sfor_cl.subspaces.features import (
    HistoricalFeatureCollector,
    adaptive_historical_subspace,
)
from sfor_cl.training.audit import ProtocolAudit, TaskAudit
from sfor_cl.training.checkpoint import (
    build_stage_checkpoint,
    load_latest_stage,
    save_torch_checkpoint,
)
from sfor_cl.training.engine import ContinualEngine, EngineCallbacks, TaskRuntime
from sfor_cl.training.mechanism_trace import MechanismTraceController
from sfor_cl.training.replay_dataset import FixedBudgetReplayDataset
from sfor_cl.training.scheduler import (
    ConstantScheduler,
    build_linear_scheduler,
    optimizer_step_count,
)


def causal_lm_loss(logits: Any, labels: Any, *, vocab_size: int) -> Any:
    """Compute the shifted CE loss outside the model for device-mapped models.

    Qwen3's built-in loss path can launch the loss kernel on the wrong device
    when ``device_map=auto`` shards a model across GPUs. Keeping the causal
    shift explicit preserves the Transformers loss definition while ensuring
    labels and logits are colocated before ``cross_entropy``.
    """
    import torch.nn.functional as functional

    if logits.ndim != 3 or labels.ndim != 2:
        raise ValueError("causal LM logits/labels must be rank 3/rank 2")
    if logits.shape[:2] != labels.shape:
        raise ValueError(
            "causal LM logits and labels must have matching sequence shape"
        )
    shifted_labels = functional.pad(labels, (0, 1), value=-100)[..., 1:].contiguous()
    shifted_logits = logits.float().contiguous().view(-1, vocab_size)
    shifted_labels = shifted_labels.view(-1).to(device=shifted_logits.device)
    return functional.cross_entropy(
        shifted_logits,
        shifted_labels,
        ignore_index=-100,
    )


def model_requires_cuda_move(model: Any) -> bool:
    if hasattr(model, "hf_device_map"):
        return False
    parameter = next(iter(model.parameters()), None)
    if parameter is None:
        return True
    return getattr(parameter.device, "type", None) != "cuda"


def restore_feature_collector(
    method_name: str,
    runtime_state: dict[str, Any],
    *,
    force: bool = False,
) -> HistoricalFeatureCollector | None:
    if not force and not requires_feature_collector(method_name):
        return None
    collector = HistoricalFeatureCollector(256)
    saved = runtime_state.pop("feature_collector", None)
    if saved is not None:
        if not isinstance(saved, dict):
            raise RuntimeError("checkpoint feature collector state must be a mapping")
        collector.load_state_dict(saved)
    return collector


def batched_rows(rows: Iterable[Any], batch_size: int) -> Iterator[tuple[Any, ...]]:
    if batch_size <= 0:
        raise ValueError("batch size must be positive")
    iterator = iter(rows)
    while batch := tuple(islice(iterator, batch_size)):
        yield batch


def is_reference_method(name: str) -> bool:
    return name in {"per_task_ft", "mtl", "per_task_lora", "mtl_lora"}


def requires_feature_collector(name: str) -> bool:
    return name in {
        "sfor",
        "mature_sfor",
        "base_svd",
        "projected_lora",
        "projected_lora_wrp",
        "projected_lora_freeze_b",
        "olora_bsr",
        "olora_wrp_only",
        "olora_effective_only",
        "olora_bsr_clean",
        "sd_lora_bsr",
        "bod_projected_lora",
        "bod_olora",
        "olora_hard_only",
        "olora_retraction_only",
        "olora_retraction_projection",
        "olora_wrp_diagnostic",
    }


def detach_mechanism_feature_hooks(context: Any, trace_controller: Any) -> None:
    """Detach Task-1 feature hooks before stage evaluation forwards run."""
    if trace_controller is None or context.task_index != 0:
        return
    collector = context.method_data.get("feature_collector")
    if collector is None:
        raise RuntimeError("mechanism trace has no Task-1 feature collector")
    collector.remove_hooks()


def should_record_probe(
    completed_optimizer_steps: int,
    interval: int,
    *,
    is_task_endpoint: bool = False,
) -> bool:
    if interval <= 0:
        raise ValueError("probe interval must be positive")
    return completed_optimizer_steps > 0 and (
        completed_optimizer_steps % interval == 0 or is_task_endpoint
    )


def replay_sequence_step_count(
    *,
    current_batch_counts: tuple[int, ...],
    task_example_counts: tuple[int, ...],
    replay_capacity: int,
    micro_batch_size: int,
    epochs: int,
    accumulation: int,
) -> int:
    if len(current_batch_counts) != len(task_example_counts):
        raise ValueError("replay task batch/example counts must align")
    if replay_capacity <= 0 or micro_batch_size <= 0:
        raise ValueError("replay capacity and micro batch size must be positive")
    return sum(
        optimizer_step_count(current_batches, epochs, accumulation)
        for current_batches in current_batch_counts
    )


def estimate_diagonal_fisher(
    model: Any,
    batches: Iterable[dict[str, Any]],
    optimizer: Any,
    *,
    sample_budget: int,
    device: Any,
) -> EwcState:
    if sample_budget <= 0:
        raise ValueError("Fisher sample budget must be positive")
    import torch

    tracked = {
        name: parameter
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    fisher = {
        name: torch.zeros_like(parameter, device="cpu", dtype=torch.float32)
        for name, parameter in tracked.items()
    }
    means = {
        name: parameter.detach().cpu().float().clone().numpy()
        for name, parameter in tracked.items()
    }
    seen_examples = 0
    was_training = model.training
    model.eval()
    try:
        for batch in batches:
            batch_size = next(iter(batch.values())).shape[0]
            for index in range(batch_size):
                if seen_examples == sample_budget:
                    break
                optimizer.zero_grad()
                single = {
                    name: value[index : index + 1].to(device)
                    for name, value in batch.items()
                }
                output = model(
                    **{
                        name: value
                        for name, value in single.items()
                        if name != "labels"
                    }
                )
                loss = getattr(output, "loss", None)
                if loss is None:
                    loss = causal_lm_loss(
                        output.logits,
                        single["labels"],
                        vocab_size=model.config.vocab_size,
                    )
                loss.backward()
                for name, parameter in tracked.items():
                    if parameter.grad is not None:
                        fisher[name] += parameter.grad.detach().cpu().float().square()
                seen_examples += 1
            if seen_examples == sample_budget:
                break
    finally:
        optimizer.zero_grad()
        model.train(was_training)
    if seen_examples != sample_budget:
        raise RuntimeError(
            f"Fisher requested {sample_budget} examples, found {seen_examples}"
        )
    return EwcState(
        means=means,
        fisher={
            name: (value / seen_examples).numpy() for name, value in fisher.items()
        },
        sample_count=seen_examples,
    )


def collect_masked_task_features(
    model: Any,
    dataset: Any,
    collate: Any,
    *,
    batch_size: int,
    sample_budget: int,
    device: Any,
) -> tuple[dict[str, np.ndarray], int]:
    import torch
    from torch.utils.data import DataLoader

    handles = list(iter_peft_lora_handles(model))
    collector = HistoricalFeatureCollector(sample_budget)
    collector.attach(handles)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate,
    )
    forward_count = 0
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for batch in loader:
                moved = {name: value.to(device) for name, value in batch.items()}
                collector.set_attention_mask(moved["attention_mask"])
                try:
                    model(**moved)
                finally:
                    collector.set_attention_mask(None)
                forward_count += 1
                if collector.reached_budget([handle.name for handle in handles]):
                    break
    finally:
        collector.remove_hooks()
        model.train(was_training)
    features: dict[str, np.ndarray] = {}
    for handle in handles:
        chunks = collector.samples.get(handle.name, [])
        if not chunks:
            raise RuntimeError(f"no masked task features captured for {handle.name}")
        features[handle.name] = torch.cat(chunks, dim=0).numpy()
    return features, forward_count


def preflight_assets(config: RootConfig) -> None:
    official_verified = False
    if config.benchmark.name in OFFICIAL_BENCHMARKS:
        manifest = verify_official_asset(OFFICIAL_DATA_ROOT)
        manifest_tasks = manifest["tasks"]
        for task in config.benchmark.tasks:
            record = manifest_tasks.get(task.name)
            if record is None:
                raise FileNotFoundError(
                    f"official asset does not contain configured task {task.name}"
                )
            if task.train_samples != record["train"]["limit"]:
                raise RuntimeError(
                    f"official train cap mismatch for {task.name}: "
                    f"config={task.train_samples}, "
                    f"manifest={record['train']['limit']}"
                )
            expected_test_samples = (
                record["test"]["source_row_count"]
                if config.benchmark.name == OFFICIAL_BENCHMARK_V3
                else record["test"]["limit"]
            )
            if task.test_samples != expected_test_samples:
                raise RuntimeError(
                    f"official test cap mismatch for {task.name}: "
                    f"config={task.test_samples}, "
                    f"manifest={expected_test_samples}"
                )
        official_verified = True
    model_lock = Path("model/lock.json")
    if not model_lock.is_file():
        raise FileNotFoundError(
            f"missing verified model; run python model/download.py {config.model.alias}"
        )
    lock = json.loads(model_lock.read_text(encoding="utf-8"))
    if config.model.alias not in lock.get("assets", {}):
        raise FileNotFoundError(
            f"missing verified model; run python model/download.py {config.model.alias}"
        )
    if official_verified:
        return
    data_lock = Path("data/lock.json")
    locked_data = (
        json.loads(data_lock.read_text(encoding="utf-8")).get("assets", {})
        if data_lock.is_file()
        else {}
    )
    missing = [
        task.name for task in config.benchmark.tasks if task.name not in locked_data
    ]
    if missing:
        commands = "; ".join(f"python data/download.py {name}" for name in missing)
        raise FileNotFoundError(f"missing prepared datasets: {missing}; run {commands}")
    if config.experiment.variant in {"main_outcomes", "fixed_total_rank"}:
        content_lock = Path("data/content_lock.json")
        if not content_lock.is_file():
            raise FileNotFoundError(
                "missing prepared-data content lock; run "
                "python data/build_content_lock.py"
            )
        content_assets = json.loads(
            content_lock.read_text(encoding="utf-8")
        ).get("assets", {})
        missing_content = [
            task.name
            for task in config.benchmark.tasks
            if task.name not in content_assets
        ]
        if missing_content:
            raise FileNotFoundError(
                f"prepared-data content lock is missing {missing_content}"
            )


class _TokenizedRows:
    def __init__(
        self,
        rows: Any,
        task: str,
        tokenizer: Any,
        max_length: int = 1024,
        prompt_template: str | None = None,
    ) -> None:
        self.rows = rows
        self.task = task
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.prompt_template = prompt_template

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        example = format_task(
            self.task,
            dict(self.rows[index]),
            prompt_template=self.prompt_template,
        )
        target = self.tokenizer(
            example.target + self.tokenizer.eos_token, add_special_tokens=False
        )["input_ids"]
        target = target[: self.max_length]
        prompt_budget = self.max_length - len(target)
        if self.task in OFFICIAL_TASK_SPECS:
            prompt = tokenize_official_prompt(
                example.prompt,
                self.tokenizer,
                max_tokens=prompt_budget,
                prompt_template=(
                    self.prompt_template or OFFICIAL_PROMPT_QWEN_ENHANCED
                ),
            )
        else:
            prompt = self.tokenizer(
                example.prompt, add_special_tokens=True
            )["input_ids"]
            prompt = prompt[-prompt_budget:] if prompt_budget else []
        input_ids = prompt + target
        labels = [-100] * len(prompt) + target
        return {
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "labels": labels,
        }


def _collate(tokenizer: Any) -> Any:
    def collate(rows: list[dict[str, list[int]]]) -> dict[str, Any]:
        import torch

        length = max(len(row["input_ids"]) for row in rows)
        input_ids, attention, labels = [], [], []
        for row in rows:
            padding = length - len(row["input_ids"])
            input_ids.append(row["input_ids"] + [tokenizer.pad_token_id] * padding)
            attention.append(row["attention_mask"] + [0] * padding)
            labels.append(row["labels"] + [-100] * padding)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    return collate


def _load_splits(
    config: RootConfig, tokenizer: Any
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None]:
    try:
        from torch.utils.data import DataLoader
    except ImportError as exc:
        raise RuntimeError(
            "Install the project ML dependencies before training"
        ) from exc
    load_from_disk = None
    if config.benchmark.name not in OFFICIAL_BENCHMARKS:
        try:
            from datasets import load_from_disk as _load_from_disk
        except ImportError as exc:
            raise RuntimeError(
                "Install the project ML dependencies before training"
            ) from exc
        load_from_disk = _load_from_disk
    train_loaders: dict[str, Any] = {}
    test_rows: dict[str, Any] = {}
    validation_tasks: list[tuple[str, tuple[int, ...]]] = []
    content_assets: dict[str, Any] = {}
    if (
        config.benchmark.name not in OFFICIAL_BENCHMARKS
        and config.experiment.variant in {"main_outcomes", "fixed_total_rank"}
    ):
        content_assets = json.loads(
            Path("data/content_lock.json").read_text(encoding="utf-8")
        )["assets"]
    for task_index, task in enumerate(config.benchmark.tasks):
        train_limit = min(
            task.train_samples,
            config.experiment.train_sample_cap or task.train_samples,
        )
        test_limit = min(
            task.test_samples,
            config.experiment.test_sample_cap or task.test_samples,
        )
        if config.benchmark.name in OFFICIAL_BENCHMARKS:
            train = load_official_rows(
                OFFICIAL_DATA_ROOT, task.name, "train", train_limit
            )
            test = (
                None
                if config.experiment.variant == "validation_only"
                else load_official_rows(
                    OFFICIAL_DATA_ROOT, task.name, "test", test_limit
                )
            )
        else:
            assert load_from_disk is not None
            root = Path("data/prepared") / task.name
            train = load_from_disk(root / "train")
            test = (
                None
                if config.experiment.variant == "validation_only"
                else load_from_disk(root / "test")
            )
            if config.experiment.train_sample_cap is not None:
                train = train.select(range(min(len(train), train_limit)))
            if test is not None and config.experiment.test_sample_cap is not None:
                test = test.select(range(min(len(test), test_limit)))
        if content_assets:
            if test is None:
                raise RuntimeError("content-locked experiment has no test split")
            verify_dataset_content(
                train,
                content_assets[task.name]["train"],
                expected_rows=task.train_samples,
            )
            verify_dataset_content(
                test,
                content_assets[task.name]["test"],
                expected_rows=task.test_samples,
            )
        if config.experiment.variant == "validation_only":
            selected = validation_indices(len(train), task_index=task_index)
            validation_tasks.append((task.name, selected))
            selected_set = set(selected)
            if config.benchmark.name in OFFICIAL_BENCHMARKS:
                test_rows[task.name] = [train[index] for index in selected]
                train = [
                    row for index, row in enumerate(train) if index not in selected_set
                ]
            else:
                test_rows[task.name] = train.select(selected)
                train = train.select(
                    [index for index in range(len(train)) if index not in selected_set]
                )
        else:
            if test is None:
                raise RuntimeError("test split is unavailable outside validation")
            test_rows[task.name] = test
        dataset = _TokenizedRows(
            train,
            task.name,
            tokenizer,
            max_length=config.trainer.max_input_length,
            prompt_template=config.benchmark.prompt_template,
        )
        generator = __import__("torch").Generator().manual_seed(config.seed)
        train_loaders[task.name] = DataLoader(
            dataset,
            batch_size=config.trainer.micro_batch_size,
            shuffle=True,
            generator=generator,
            collate_fn=_collate(tokenizer),
        )
    validation = (
        validation_split_metadata(
            tuple(validation_tasks), seed=42, fraction=0.1
        )
        if validation_tasks
        else None
    )
    return train_loaders, test_rows, validation


def _model_input_device(model: Any) -> Any:
    return model.get_input_embeddings().weight.device


def _score_predictions(
    task: TaskConfig, predictions: list[str], references: list[str]
) -> tuple[float, int]:
    if task.metric == "numeric_exact_match":
        parsed = [
            (parse_numeric_answer(p), parse_numeric_answer(r))
            for p, r in zip(predictions, references, strict=True)
        ]
        failures = sum(prediction is None for prediction, _ in parsed)
        return sum(
            prediction is not None and prediction == reference
            for prediction, reference in parsed
        ) / len(parsed), failures
    if task.metric == "option_accuracy":
        parsed = [
            (parse_choice(p), parse_choice(r))
            for p, r in zip(predictions, references, strict=True)
        ]
        failures = sum(prediction is None for prediction, _ in parsed)
        return sum(
            prediction is not None and prediction == reference
            for prediction, reference in parsed
        ) / len(parsed), failures
    if task.metric == "rouge_l":
        return sum(
            rouge_l_f1(p, r) for p, r in zip(predictions, references, strict=True)
        ) / len(references), 0
    if not task.labels:
        raise ValueError(f"classification task {task.name} has no schema labels")
    if task.metric == "official_exact_match":
        return official_exact_match(predictions, references, task.labels)
    return class_accuracy(predictions, references, task.labels)


def _label_token_paths(
    tokenizer: Any, labels: tuple[str, ...]
) -> tuple[tuple[int, ...], ...]:
    eos_token = getattr(tokenizer, "eos_token", None)
    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    if eos_token is None or eos_token_id is None:
        raise ValueError("option-constrained generation requires an EOS token")
    paths: list[tuple[int, ...]] = []
    for label in labels:
        token_ids = tuple(
            int(token)
            for token in tokenizer(
                label + eos_token, add_special_tokens=False
            )["input_ids"]
        )
        if not token_ids or token_ids[-1] != int(eos_token_id):
            raise ValueError(f"label path does not terminate in EOS: {label!r}")
        paths.append(token_ids)
    if len(set(paths)) != len(labels):
        raise ValueError("official labels do not have unique token paths")
    return tuple(paths)


def _mechanism_trace_enabled(config: RootConfig) -> bool:
    return config.experiment.variant in {
        "mechanism_trace_v1",
        "projected_ablation_v1",
        "sfor_family_trace_v1",
        "olora_component_trace_v1",
        "olora_component_ablation_v1",
    }


def _endpoint_probe_enabled(config: RootConfig) -> bool:
    return config.experiment.variant in {
        "rank_ablation_v1",
        "qwen3_scaling_v1",
    }


def _build_mechanism_probe(
    config: RootConfig,
    tokenizer: Any,
    task: TaskConfig,
    rows: Any,
) -> tuple[
    list[dict[str, Any]],
    tuple[Any, ...],
    tuple[tuple[int, ...], ...],
    ProbeAssetManifest,
]:
    from torch.utils.data import DataLoader

    source_rows = [dict(row) for row in rows]
    indices = select_stratified_probe(
        source_rows,
        task.labels,
        size=config.probe.logit_anchor_samples,
        seed=config.probe.analysis_seed,
    )
    selected = [source_rows[index] for index in indices]
    examples = [
        format_task(
            task.name,
            row,
            prompt_template=config.benchmark.prompt_template,
        )
        for row in selected
    ]
    manifest = ProbeAssetManifest.build(
        task=task.name,
        split="test",
        rows=selected,
        source_indices=indices,
        labels=task.labels,
        serialized_prompts=[example.prompt for example in examples],
        seed=config.probe.analysis_seed,
        asset_hash=config.experiment.asset_manifest_hash,
    )
    dataset = _TokenizedRows(
        selected,
        task.name,
        tokenizer,
        max_length=config.trainer.max_input_length,
        prompt_template=config.benchmark.prompt_template,
    )
    batches = tuple(
        DataLoader(
            dataset,
            batch_size=config.probe.batch_size,
            shuffle=False,
            collate_fn=_collate(tokenizer),
        )
    )
    return selected, batches, _label_token_paths(tokenizer, task.labels), manifest


def _prefix_constraint(
    paths: tuple[tuple[int, ...], ...], prompt_width: int
) -> Any:
    eos_token_id = paths[0][-1]

    def allowed_tokens(batch_id: int, input_ids: Any) -> list[int]:
        del batch_id
        generated = tuple(int(token) for token in input_ids[prompt_width:].tolist())
        completed = any(
            generated[: len(path)] == path
            and all(token == eos_token_id for token in generated[len(path) :])
            for path in paths
            if len(generated) >= len(path)
        )
        if completed:
            return [eos_token_id]
        allowed = {
            path[len(generated)]
            for path in paths
            if len(generated) < len(path) and path[: len(generated)] == generated
        }
        if not allowed:
            raise RuntimeError(
                "generated prefix is outside official option token paths"
            )
        return sorted(allowed)

    return allowed_tokens


def _lwf_loss_components(diagnostics: list[Any]) -> dict[str, float]:
    if not diagnostics:
        raise ValueError("LwF task has no optimizer-step diagnostics")
    count = len(diagnostics)
    ce = sum(float(item.ce) for item in diagnostics) / count
    raw_kl = sum(float(item.raw_kl) for item in diagnostics) / count
    weighted_kl = sum(float(item.weighted_kl) for item in diagnostics) / count
    ratio = sum(float(item.ratio) for item in diagnostics) / count
    return {
        "raw_kl": raw_kl,
        "weighted_kl": weighted_kl,
        "total": ce + weighted_kl,
        "weighted_kl_to_ce": ratio,
    }


def _effective_bsr_loss_components(method_data: dict[str, Any]) -> dict[str, float]:
    diagnostics = method_data.get("effective_bsr_loss", {})
    count = int(diagnostics.get("count", 0))
    if count == 0:
        return {"bsr_effective_weighted": 0.0, "bsr_effective_raw": 0.0}
    if count < 0:
        raise ValueError("effective-update BSR loss count cannot be negative")
    weighted = float(diagnostics.get("weighted_sum", float("nan"))) / count
    raw = float(diagnostics.get("raw_sum", float("nan"))) / count
    if not math.isfinite(weighted) or not math.isfinite(raw):
        raise FloatingPointError("effective-update BSR diagnostics are non-finite")
    return {"bsr_effective_weighted": weighted, "bsr_effective_raw": raw}


def _optimizer_state_bytes(optimizer: Any) -> int:
    import torch

    def tensor_bytes(value: Any) -> int:
        if isinstance(value, torch.Tensor):
            return int(value.numel() * value.element_size())
        if isinstance(value, dict):
            return sum(tensor_bytes(item) for item in value.values())
        if isinstance(value, (list, tuple)):
            return sum(tensor_bytes(item) for item in value)
        return 0

    return tensor_bytes(optimizer.state)


def _evaluate_task(
    model: Any,
    tokenizer: Any,
    task: TaskConfig,
    rows: Any,
    max_new_tokens: int,
    batch_size: int,
    decoding: str = "free_greedy",
    prompt_template: str | None = None,
) -> tuple[float, list[dict[str, Any]], int]:
    import torch

    predictions: list[str] = []
    references: list[str] = []
    records: list[dict[str, Any]] = []
    model.eval()
    device = _model_input_device(model)
    with torch.inference_mode():
        indexed_rows = enumerate(rows)
        for batch in batched_rows(indexed_rows, batch_size):
            examples: list[tuple[int, FormattedExample]] = [
                (
                    index,
                    format_task(
                        task.name,
                        dict(row),
                        prompt_template=prompt_template,
                    ),
                )
                for index, row in batch
            ]
            encoded = tokenizer(
                [example.prompt for _, example in examples],
                return_tensors="pt",
                padding=True,
            ).to(device)
            generation_options: dict[str, Any] = {}
            if decoding == "manifest_option_constrained_greedy":
                if not task.labels:
                    raise ValueError("option-constrained task has no manifest labels")
                paths = _label_token_paths(tokenizer, task.labels)
                if max(len(path) for path in paths) > max_new_tokens:
                    raise ValueError(
                        "max_new_tokens cannot contain every official label"
                    )
                generation_options["prefix_allowed_tokens_fn"] = _prefix_constraint(
                    paths, encoded["input_ids"].shape[1]
                )
            elif decoding != "free_greedy":
                raise ValueError(f"unsupported evaluation decoding: {decoding}")
            output = model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                **generation_options,
            )
            generated = output[:, encoded["input_ids"].shape[1] :]
            decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
            for (index, example), raw_prediction in zip(examples, decoded, strict=True):
                raw_prediction = raw_prediction.strip()
                predictions.append(raw_prediction)
                references.append(example.target)
                parser = (
                    parse_exact_class_label
                    if task.metric == "official_exact_match"
                    else parse_class_label
                )
                parsed_prediction = (
                    parser(raw_prediction, task.labels)
                    if task.labels
                    else raw_prediction
                )
                records.append(
                    {
                        "index": index,
                        "task": task.name,
                        "prediction": parsed_prediction,
                        "raw_prediction": raw_prediction,
                        "reference": example.target,
                        "illegal_label": bool(
                            task.labels and parsed_prediction is None
                        ),
                    }
                )
    model.train()
    score, failures = _score_predictions(task, predictions, references)
    return score, records, failures


def run_experiment(config: RootConfig) -> int:
    require_main_selection(config)
    preflight_assets(config)
    if is_reference_method(config.method.name):
        from sfor_cl.training.reference_runner import run_reference_experiment

        return run_reference_experiment(config)
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required for a real run; install this project"
        ) from exc
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    model, tokenizer = load_model_and_tokenizer(
        config.model, config.method, config.trainer.precision
    )
    if torch.cuda.is_available() and model_requires_cuda_move(model):
        model.to("cuda")
    train_loaders, test_rows, validation = _load_splits(config, tokenizer)
    strategy: Any = create_method(config.method.name, config.method, seed=config.seed)
    replay_collate = _collate(tokenizer)
    run_config = asdict(config)
    store = RunStore(
        Path(config.experiment.output_root), stable_run_id(run_config), run_config
    )
    store.initialize()
    benchmark_tasks = tuple(task.name for task in config.benchmark.tasks)
    task_limit = config.experiment.max_tasks or len(benchmark_tasks)
    tasks = benchmark_tasks[:task_limit]
    partial_sequence = task_limit < len(benchmark_tasks)
    store.update_manifest(
        {
            "benchmark": config.benchmark.name,
            "protocol_contract": {
                "protocol_hash": config.experiment.protocol_hash,
                "asset_manifest_hash": config.experiment.asset_manifest_hash,
                "tasks": list(tasks),
                "benchmark_tasks": list(benchmark_tasks),
                "partial_sequence": partial_sequence,
                "max_tasks": task_limit,
                "train_caps": {
                    task.name: min(
                        task.train_samples,
                        config.experiment.train_sample_cap or task.train_samples,
                    )
                    for task in config.benchmark.tasks
                },
                "test_caps": {
                    task.name: min(
                        task.test_samples,
                        config.experiment.test_sample_cap or task.test_samples,
                    )
                    for task in config.benchmark.tasks
                },
                "labels": {
                    task.name: list(task.labels) for task in config.benchmark.tasks
                },
                "evaluation_decoding": config.evaluation.decoding,
                "prompt_template": config.benchmark.prompt_template,
                "metrics": {
                    task.name: task.metric for task in config.benchmark.tasks
                },
            },
        }
    )
    if validation is not None:
        store.update_manifest({"validation": validation})
    if config.experiment.variant == "main_outcomes":
        store.update_manifest(
            {
                "selection": {
                    "selection_mode": config.experiment.selection_mode,
                    "candidate_id": config.experiment.selection_candidate_id,
                    "validation_config_hash": config.experiment.selection_config_hash,
                    "validation_split_hash": config.experiment.validation_split_hash,
                }
            }
        )
    hardware = {
        "cuda_available": torch.cuda.is_available(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "precision": config.trainer.precision,
        "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "gpu_name": torch.cuda.get_device_name()
        if torch.cuda.is_available()
        else "cpu",
        "gpu_total_bytes": (
            int(torch.cuda.get_device_properties(0).total_memory)
            if torch.cuda.is_available()
            else 0
        ),
    }
    store.update_manifest({"resource_costs": {"hardware": hardware}})
    provenance = METHOD_PROVENANCE.get(config.method.name)
    if provenance is not None:
        store.update_manifest({"provenance": asdict(provenance)})
    protocol_audit = ProtocolAudit(config.method.name)
    evaluation_costs: list[dict[str, Any]] = []
    score_matrix = np.full((len(tasks), len(tasks)), np.nan, dtype=np.float64)
    task_specs = {task.name: task for task in config.benchmark.tasks}
    trace_enabled = _mechanism_trace_enabled(config)
    probes = ProbeRecorder()
    stage_probes = ProbeRecorder()
    previous_probe_factors: dict[str, tuple[Any, Any, float]] = {}
    task_start_factors: dict[str, tuple[Any, Any, float]] = {}
    anchor_references: dict[str, tuple[Any, Any]] = {}
    anchor_layer_inputs: dict[str, dict[str, list[Any]]] = {}
    mechanism_projectors: dict[str, Any] = {}
    trace_controller: MechanismTraceController | None = None
    trace_probe_rows: list[dict[str, Any]] = []
    if trace_enabled:
        if tasks[:2] != ("dbpedia", "amazon"):
            raise RuntimeError(
                "mechanism trace requires Order-1 DBpedia then Amazon"
            )
        if config.probe.anchor_samples != config.probe.logit_anchor_samples:
            raise RuntimeError(
                "mechanism trace requires one shared factor/logit probe size"
            )
        (
            trace_probe_rows,
            trace_probe_batches,
            trace_option_paths,
            trace_manifest,
        ) = _build_mechanism_probe(
            config, tokenizer, task_specs[tasks[0]], test_rows[tasks[0]]
        )

        def free_generation_probe() -> float:
            score, _, _ = _evaluate_task(
                model,
                tokenizer,
                task_specs[tasks[0]],
                trace_probe_rows,
                config.evaluation.max_new_tokens,
                config.evaluation.batch_size,
                "free_greedy",
                config.benchmark.prompt_template,
            )
            return score

        trace_controller = MechanismTraceController(
            model=model,
            method=config.method.name,
            seed=config.seed,
            trace_task_index=config.probe.trace_task_index,
            interval=config.probe.every_optimizer_steps,
            probe_batches=trace_probe_batches,
            option_token_paths=trace_option_paths,
            device=_model_input_device(model),
            probe_manifest=trace_manifest,
            free_generation_evaluator=free_generation_probe,
            wrp_violations_getter=lambda: dict(
                getattr(strategy, "last_wrp_violations", {})
            ),
        )
    resume = load_latest_stage(model, strategy, store)
    restored_runtime_state = dict(resume.runtime_state)
    restored_evaluation_costs = restored_runtime_state.pop("evaluation_costs", [])
    if not isinstance(restored_evaluation_costs, list):
        raise RuntimeError("checkpoint evaluation costs must be a list")
    evaluation_costs.extend(restored_evaluation_costs)
    if resume.score_matrix is not None:
        restored_scores = np.asarray(resume.score_matrix, dtype=np.float64)
        if restored_scores.shape != score_matrix.shape:
            raise RuntimeError("checkpoint score matrix differs from the task sequence")
        score_matrix = restored_scores
    if resume.protocol_audit:
        if resume.protocol_audit.get("method") != config.method.name:
            raise RuntimeError("checkpoint protocol method differs from configuration")
        protocol_audit.tasks = [
            TaskAudit(**task) for task in resume.protocol_audit.get("tasks", [])
        ]
    if trace_controller is not None and resume.next_task_index > 0:
        anchor_path = (
            store.root
            / "stages"
            / "stage_01"
            / "mechanism_anchor.safetensors"
        )
        if not anchor_path.is_file():
            raise RuntimeError("resumed mechanism run has no Task-1 compact anchor")
        trace_controller.load_anchor(anchor_path)

    def loss(task: str, batch: dict[str, Any]) -> Any:
        del task
        device = _model_input_device(model)
        moved = {name: value.to(device) for name, value in batch.items()}
        collector = engine.context.method_data.get("feature_collector")
        forward_inputs = {
            name: value for name, value in moved.items() if name != "labels"
        }
        wants_hidden_teacher = (
            config.method.name == "cl_lora" and engine.context.task_index > 0
        )
        if wants_hidden_teacher:
            forward_inputs["output_hidden_states"] = True
        if collector is not None:
            collector.set_attention_mask(moved["attention_mask"])
        try:
            output = model(**forward_inputs, labels=None)
        except TypeError:
            if not wants_hidden_teacher:
                raise
            output = model(**moved, labels=None)
        ce_loss = causal_lm_loss(
            output.logits,
            moved["labels"],
            vocab_size=model.config.vocab_size,
        )
        if config.method.name == "lwf" and engine.context.task_index > 0:
            teacher = teacher_forward(model, strategy.teacher_parameters, moved)
            engine.context.method_data["auxiliary_forwards"] = (
                engine.context.method_data.get("auxiliary_forwards", 0) + 1
            )
            distillation = masked_token_kl(
                output.logits,
                teacher.logits,
                moved["labels"],
                strategy.temperature,
            )
            engine.context.method_data["distillation_loss"] = (
                lambda requested_temperature, value=distillation: value
            )
        elif config.method.name == "cl_lora" and engine.context.task_index > 0:
            teacher = teacher_forward(
                model, strategy.teacher_parameters, forward_inputs
            )
            engine.context.method_data["auxiliary_forwards"] = (
                engine.context.method_data.get("auxiliary_forwards", 0) + 1
            )
            student_hidden = getattr(output, "hidden_states", None)
            teacher_hidden = getattr(teacher, "hidden_states", None)
            if student_hidden is None or teacher_hidden is None:
                distillation = ce_loss.new_zeros(())
            else:
                distillation = answer_token_hidden_mse(
                    student_hidden[-1], teacher_hidden[-1], moved["labels"]
                )
            engine.context.method_data["distillation_loss"] = (
                lambda requested_temperature, value=distillation: value
            )
        engine.context.method_data.setdefault("task_losses", []).append(
            float(ce_loss.detach().item())
        )
        return ce_loss

    def training_batches(task: str, epoch: int) -> Any:
        loader = train_loaders[task]
        if config.method.name not in {"replay", "replay_5pct"}:
            return list(loader)
        if not strategy.memory.rows:
            engine.context.method_data["replay_replacement_count"] = 0
            return list(loader)
        from torch.utils.data import DataLoader

        mixed = FixedBudgetReplayDataset(
            loader.dataset,
            strategy.memory.rows,
            strategy.fraction,
            config.seed,
            engine.context.task_index,
        )
        engine.context.method_data["replay_replacement_count"] = mixed.replacement_count
        generator = torch.Generator().manual_seed(config.seed + epoch)
        return list(
            DataLoader(
                mixed,
                batch_size=config.trainer.micro_batch_size,
                shuffle=True,
                generator=generator,
                collate_fn=replay_collate,
            )
        )

    def planned_steps(task: str) -> int:
        current_batches = len(train_loaders[task])
        return optimizer_step_count(
            current_batches,
            config.trainer.epochs,
            config.trainer.gradient_accumulation_steps,
        )

    def build_task_runtime(context: Any, planned: int) -> TaskRuntime:
        if (
            trace_enabled
            and context.task_index == 0
            and config.method.name in {"olora", "olora_wrp_diagnostic"}
        ):
            collector = context.method_data.get("feature_collector")
            if collector is None:
                raise RuntimeError("mechanism O-LoRA requires a feature collector")
            collector.attach(list(iter_peft_lora_handles(model)))
        parameters = tuple(
            parameter for parameter in model.parameters() if parameter.requires_grad
        )
        if not parameters:
            raise RuntimeError(f"no trainable parameters for task {context.task_name}")
        optimizer = strategy.build_optimizer(parameters, config.trainer)
        context.method_data.setdefault("task_started_at", time.perf_counter())
        context.method_data["task_initial_lr"] = float(optimizer.param_groups[0]["lr"])
        context.method_data["task_trainable_parameters"] = sum(
            parameter.numel() for parameter in parameters
        )
        context.method_data["task_losses"] = []
        scheduler = (
            build_linear_scheduler(optimizer, planned)
            if config.trainer.scheduler == "linear"
            else ConstantScheduler()
        )
        return TaskRuntime(optimizer, scheduler, planned)

    def save_stage(context: Any) -> None:
        handles = list(iter_peft_lora_handles(model))
        losses = context.method_data.get("task_losses", [])
        loss_components = {
            "ce": float(sum(losses) / len(losses)) if losses else 0.0
        }
        if config.method.name == "lwf":
            start = int(context.method_data.get("task_lwf_diagnostics_start", 0))
            diagnostics = context.method_data.get("lwf_diagnostics", [])[start:]
            loss_components.update(_lwf_loss_components(diagnostics))
        if config.method.name in {
            "bod_projected_lora",
            "bod_olora",
            "olora_effective_only",
            "olora_bsr_clean",
        }:
            loss_components.update(_effective_bsr_loss_components(context.method_data))
        gorp_svd = context.method_data.get("gorp_svd", [])
        collector = context.method_data.get("feature_collector")
        feature_svd = (
            dict(getattr(collector, "last_projector_diagnostics", {}))
            if collector is not None
            else {}
        )
        inflora_svd = [
            item
            for item in context.method_data.get("inflora_diagnostics", [])
            if item.get("task_index") == context.task_index
        ]
        fisher_examples = 0
        if config.method.name == "ewc" and strategy.states:
            fisher_examples = strategy.states[-1].sample_count
        violations = getattr(strategy, "last_wrp_violations", {})
        method_resources: dict[str, Any] = {}
        if config.method.name == "gorp":
            trainable = context.method_data.get("gorp_trainable_parameters", {})
            latest_svd = gorp_svd[-1] if gorp_svd else {}
            method_resources = {
                "gorp_full_rank_parameters": int(trainable.get("full_rank", 0)),
                "gorp_low_rank_parameters": int(trainable.get("low_rank", 0)),
                "gorp_svd_seconds": float(latest_svd.get("duration_seconds", 0.0)),
                "gorp_peak_matrix_elements": int(
                    latest_svd.get("peak_elements", 0)
                ),
                "gorp_svd_shapes": list(latest_svd.get("shapes", [])),
                "gorp_svd_ranks": dict(latest_svd.get("ranks", {})),
            }
        elif inflora_svd:
            method_resources = {
                "inflora_svd_seconds": sum(
                    float(item.get("duration_seconds", 0.0))
                    for item in inflora_svd
                ),
                "inflora_svd_shapes": [
                    dict(item.get("matrix_shapes", {})) for item in inflora_svd
                ],
                "inflora_svd_ranks": [
                    dict(item.get("selected_ranks", {})) for item in inflora_svd
                ],
            }
        elif feature_svd:
            method_resources = {
                "feature_svd_seconds": float(
                    feature_svd.get("duration_seconds", 0.0)
                ),
                "feature_svd_peak_matrix_elements": int(
                    feature_svd.get("peak_elements", 0)
                ),
                "feature_svd_shapes": dict(feature_svd.get("shapes", {})),
                "feature_svd_ranks": dict(feature_svd.get("ranks", {})),
                "feature_svd_wide_ranks": dict(
                    feature_svd.get("wide_ranks", {})
                ),
            }
        method_resources["optimizer_state_bytes"] = _optimizer_state_bytes(
            context.optimizer
        )
        if config.method.name in {
            "bod_projected_lora",
            "bod_olora",
            "olora_effective_only",
            "olora_bsr_clean",
        }:
            narrow = dict(feature_svd.get("ranks", {}))
            wide = dict(feature_svd.get("wide_ranks", {}))
            method_resources["bsr_soft_band_widths"] = {
                name: int(wide[name]) - int(rank)
                for name, rank in narrow.items()
                if name in wide
            }
        svd_count = (
            int(gorp_svd[-1]["count"])
            if gorp_svd
            else sum(int(item.get("svd_count", 0)) for item in inflora_svd)
            if inflora_svd
            else int(feature_svd.get("count", 0))
        )
        task_audit = TaskAudit(
            task_name=context.task_name,
            task_index=context.task_index,
            planned_steps=context.planned_task_steps,
            executed_steps=context.task_optimizer_step,
            configured_lr=config.trainer.learning_rate,
            initial_lr=context.method_data["task_initial_lr"],
            final_lr=float(context.optimizer.param_groups[0]["lr"]),
            wall_time_seconds=context.method_data["task_training_finished_at"]
            - context.method_data["task_started_at"],
            peak_allocated_bytes=(
                int(torch.cuda.max_memory_allocated())
                if torch.cuda.is_available()
                else 0
            ),
            peak_reserved_bytes=(
                int(torch.cuda.max_memory_reserved())
                if torch.cuda.is_available()
                else 0
            ),
            trainable_parameters=context.method_data["task_trainable_parameters"],
            stored_parameters=sum(
                handle.a.numel() + handle.b.numel() for handle in handles
            ),
            training_examples=len(train_loaders[context.task_name].dataset),
            replay_replacements=context.method_data.get("replay_replacement_count", 0),
            fisher_examples=fisher_examples,
            auxiliary_forwards=context.method_data.get("auxiliary_forwards", 0)
            - context.method_data.get("task_auxiliary_start", 0),
            svd_count=svd_count,
            method_resources=method_resources,
            loss_components=loss_components,
            history_unchanged=context.method_data["history_check_passed"],
            wrp_post_violation=max(
                (value[1] for value in violations.values()), default=0.0
            ),
        )
        protocol_audit.finish_task(task_audit)
        store.update_manifest({"protocol": protocol_audit.to_dict()})
        payload = {"optimizer_step": context.sequence_optimizer_step}
        if hasattr(strategy, "rank_events"):
            payload["rank_events"] = strategy.rank_events
        checkpoint = build_stage_checkpoint(
            model,
            strategy,
            sequence_optimizer_step=context.sequence_optimizer_step,
            score_matrix=score_matrix,
            protocol_audit=protocol_audit.to_dict(),
            optimizer_state=context.optimizer.state_dict(),
            scheduler_state=context.scheduler.state_dict(),
            runtime_state={
                "projectors": context.method_data.get("projectors", {}),
                "historical_subspaces": context.method_data.get(
                    "historical_subspaces", {}
                ),
                "historical_subspaces_task_index": context.method_data.get(
                    "historical_subspaces_task_index"
                ),
                "evaluation_costs": list(evaluation_costs),
                "feature_collector": (
                    context.method_data["feature_collector"].state_dict()
                    if "feature_collector" in context.method_data
                    else None
                ),
            },
        )

        def write_artifacts(stage: Path) -> None:
            model.save_pretrained(stage / "adapter")
            save_torch_checkpoint(stage / "training_state.pt", checkpoint)
            if trace_controller is not None and context.task_index == 0:
                trace_controller.save_anchor(
                    stage / "mechanism_anchor.safetensors"
                )

        store.write_stage(
            context.task_index,
            context.task_name,
            payload,
            artifacts=write_artifacts,
        )

    def evaluate_stage(context: Any) -> None:
        if not config.experiment.stage_evaluation:
            return
        evaluation_started = time.perf_counter()
        detach_mechanism_feature_hooks(context, trace_controller)
        for task_index in range(context.task_index + 1):
            name = tasks[task_index]
            score, records, failures = _evaluate_task(
                model,
                tokenizer,
                task_specs[name],
                test_rows[name],
                config.evaluation.max_new_tokens,
                config.evaluation.batch_size,
                config.evaluation.decoding,
                config.benchmark.prompt_template,
            )
            score_matrix[context.task_index, task_index] = score
            for record in records:
                record["parse_failures_in_task"] = failures
            store.update_manifest(
                {
                    "label_audit": {
                        f"stage_{context.task_index + 1:02d}": {
                            name: {
                                "failures": failures,
                                "rows": len(records),
                                "illegal_label_rate": failures / len(records),
                            }
                        }
                    }
                }
            )
            write_predictions(
                store.root
                / "predictions"
                / f"stage_{context.task_index + 1:02d}_{name}.jsonl",
                records,
            )
            if config.probe.enabled and not trace_enabled and (
                config.probe.logits_kl
                or config.probe.representation_drift
                or config.probe.output_perturbation
                or config.probe.projection_energy
            ):
                anchor_rows = list(test_rows[name])[: config.probe.logit_anchor_samples]
                examples = [
                    format_task(
                        name,
                        dict(row),
                        prompt_template=config.benchmark.prompt_template,
                    )
                    for row in anchor_rows
                ]
                encoded = tokenizer(
                    [example.prompt for example in examples],
                    return_tensors="pt",
                    padding=True,
                ).to(_model_input_device(model))
                input_collector = LayerInputCollector(config.probe.anchor_samples)
                input_collector.set_attention_mask(encoded["attention_mask"])
                input_collector.attach(list(iter_peft_lora_handles(model)))
                try:
                    with torch.inference_mode():
                        anchor_output = model(**encoded, output_hidden_states=True)
                finally:
                    input_collector.remove()
                current_logits = anchor_output.logits[:, -1].detach().cpu().float()
                current_features = (
                    anchor_output.hidden_states[-1][:, -1].detach().cpu().float()
                )
                if name not in anchor_references:
                    anchor_references[name] = (
                        current_logits.to(torch.float16),
                        current_features,
                    )
                    anchor_layer_inputs[name] = input_collector.samples
                reference_logits, reference_features = anchor_references[name]
                log_kl = torch.nn.functional.kl_div(
                    torch.nn.functional.log_softmax(current_logits, dim=-1),
                    torch.nn.functional.softmax(reference_logits.float(), dim=-1),
                    reduction="batchmean",
                )
                cosine = torch.nn.functional.cosine_similarity(
                    current_features, reference_features, dim=-1
                ).mean()
                stage_probes.record(
                    task=name,
                    learned_at_stage=task_index + 1,
                    evaluated_at_stage=context.task_index + 1,
                    old_task_logits_kl=float(log_kl.item()),
                    representation_cosine=float(cosine.item()),
                    task_score=score,
                    score_change_since_acquisition=float(
                        score - score_matrix[task_index, task_index]
                    ),
                )
        if trace_controller is not None and context.task_index == 0:
            collector = context.method_data.get("feature_collector")
            if collector is None:
                raise RuntimeError("mechanism trace has no Task-1 feature collector")
            historical = context.method_data.get("historical_subspaces")
            if (
                isinstance(historical, dict)
                and context.method_data.get("historical_subspaces_task_index") == 0
            ):
                subspaces = historical
            else:
                subspaces = collector.subspaces(
                    config.method.tau,
                    config.method.k_min,
                    config.method.max_k,
                    config.method.max_k,
                )
            trace_controller.capture_task1_anchor(
                old_bases={name: value.core for name, value in subspaces.items()}
            )
        if anchor_layer_inputs:
            for handle in iter_peft_lora_handles(model):
                chunks = [
                    chunk
                    for task in tasks[: context.task_index + 1]
                    for chunk in anchor_layer_inputs.get(task, {}).get(handle.name, [])
                ]
                if not chunks:
                    continue
                subspace = adaptive_historical_subspace(
                    torch.cat(chunks, dim=0).numpy(),
                    config.method.tau,
                    config.method.k_min,
                    config.method.max_k,
                )
                mechanism_projectors[handle.name] = torch.from_numpy(subspace.projector)
        for handle in iter_peft_lora_handles(model):
            factors = (
                handle.a.detach().float().clone(),
                handle.b.detach().float().clone(),
                float(handle.layer.scaling[handle.adapter_name]),
            )
            task_start_factors[handle.name] = factors
            previous_probe_factors[handle.name] = factors
        evaluation_costs.append(
            {
                "task_name": context.task_name,
                "task_index": context.task_index,
                "wall_time_seconds": time.perf_counter() - evaluation_started,
                "evaluated_tasks": context.task_index + 1,
                "decoding": config.evaluation.decoding,
            }
        )
        store.update_manifest({"resource_costs": {"evaluation": evaluation_costs}})

    def probe_step(context: Any) -> None:
        if trace_controller is not None:
            trace_controller.on_optimizer_step(context)
            return
        step_number = context.sequence_optimizer_step
        if not config.probe.enabled or not should_record_probe(
            step_number,
            config.probe.every_optimizer_steps,
            is_task_endpoint=(
                context.task_optimizer_step == context.planned_task_steps
            ),
        ):
            return
        handles = list(iter_peft_lora_handles(model))
        if not handles:
            return

        def map_norm_squared(a: Any, b: Any) -> Any:
            gram_a = a @ a.T
            gram_b = b.T @ b
            return (gram_a * gram_b.T).sum().clamp_min(0.0)

        a_norm_squared = 0.0
        b_norm_squared = 0.0
        ba_norm_squared = 0.0
        gauge_a_norm_squared = 0.0
        gauge_b_norm_squared = 0.0
        delta_ba_norm_squared = 0.0
        task_delta_ba_norm_squared = 0.0
        output_perturbation_squared = 0.0
        output_anchor_count = 0
        blocked_delta_squared = 0.0
        for handle in handles:
            current_a = handle.a.detach().float()
            current_b = handle.b.detach().float()
            current_scaling = float(handle.layer.scaling[handle.adapter_name])
            effective_b = current_b * current_scaling
            a_norm_squared += float(current_a.square().sum().item())
            b_norm_squared += float(current_b.square().sum().item())
            ba_norm_squared += float(map_norm_squared(current_a, effective_b).item())
            layer_a_norm = float(torch.linalg.vector_norm(current_a).item())
            layer_b_norm = float(torch.linalg.vector_norm(current_b).item())
            if layer_a_norm > 0.0 and layer_b_norm > 0.0:
                gauge_scale = math.sqrt(layer_a_norm / layer_b_norm)
                gauge_a_norm_squared += float(
                    (current_a / gauge_scale).square().sum().item()
                )
                gauge_b_norm_squared += float(
                    (current_b * gauge_scale).square().sum().item()
                )
            previous = previous_probe_factors.get(handle.name)
            if previous is not None:
                old_a, old_b, old_scaling = previous
                left = torch.cat((effective_b, -old_b * old_scaling), dim=1)
                right = torch.cat((current_a, old_a), dim=0)
                layer_delta_squared = map_norm_squared(right, left)
                delta_ba_norm_squared += float(layer_delta_squared.item())
            started = task_start_factors.get(handle.name)
            if started is not None:
                start_a, start_b, start_scaling = started
                task_left = torch.cat((effective_b, -start_b * start_scaling), dim=1)
                task_right = torch.cat((current_a, start_a), dim=0)
                task_delta_ba_norm_squared += float(
                    map_norm_squared(task_right, task_left).item()
                )
                safe = mechanism_projectors.get(handle.name)
                if safe is not None:
                    safe = safe.to(device=task_right.device, dtype=task_right.dtype)
                    blocked_right = task_right - task_right @ safe
                    blocked_delta_squared += float(
                        map_norm_squared(blocked_right, task_left).item()
                    )
                old_anchor_chunks = [
                    chunk
                    for task in tasks[: context.task_index]
                    for chunk in anchor_layer_inputs.get(task, {}).get(handle.name, [])
                ]
                if old_anchor_chunks:
                    anchor = torch.cat(old_anchor_chunks, dim=0).to(
                        device=current_a.device, dtype=current_a.dtype
                    )
                    current_effect = (
                        (anchor @ current_a.T) @ current_b.T * current_scaling
                    )
                    start_effect = (anchor @ start_a.T) @ start_b.T * start_scaling
                    output_perturbation_squared += float(
                        (current_effect - start_effect).square().sum().item()
                    )
                    output_anchor_count += int(anchor.shape[0])
            previous_probe_factors[handle.name] = (
                current_a.clone(),
                current_b.clone(),
                current_scaling,
            )
        projection_ratio = (
            blocked_delta_squared / task_delta_ba_norm_squared
            if task_delta_ba_norm_squared > 0.0
            else 0.0
        )
        violations = getattr(strategy, "last_wrp_violations", {})
        probes.record(
            task=context.task_name,
            stage=context.task_index + 1,
            optimizer_step=step_number,
            learning_rate=context.optimizer.param_groups[0]["lr"],
            a_norm=math.sqrt(a_norm_squared),
            b_norm=math.sqrt(b_norm_squared),
            ba_norm=math.sqrt(ba_norm_squared),
            gauge_a_norm=math.sqrt(gauge_a_norm_squared),
            gauge_b_norm=math.sqrt(gauge_b_norm_squared),
            gauge_normalized=config.probe.gauge_normalization,
            delta_ba_norm=math.sqrt(delta_ba_norm_squared),
            task_delta_ba_norm=math.sqrt(task_delta_ba_norm_squared),
            endpoint=(
                context.task_optimizer_step == context.planned_task_steps
            ),
            task_optimizer_step=context.task_optimizer_step,
            endpoint_effective_drift_norm=math.sqrt(task_delta_ba_norm_squared),
            endpoint_old_subspace_drift_norm=(
                math.sqrt(blocked_delta_squared)
            ),
            output_perturbation_norm=math.sqrt(
                output_perturbation_squared / max(output_anchor_count, 1)
            ),
            old_task_projection_energy=projection_ratio,
            rank=max(int(handle.a.shape[0]) for handle in handles),
            wrp_pre_violation=max(
                (item[0] for item in violations.values()), default=0.0
            ),
            wrp_post_violation=max(
                (item[1] for item in violations.values()), default=0.0
            ),
            allocated_memory=(
                int(torch.cuda.max_memory_allocated())
                if torch.cuda.is_available()
                else 0
            ),
            reserved_memory=(
                int(torch.cuda.max_memory_reserved())
                if torch.cuda.is_available()
                else 0
            ),
        )

    callbacks = EngineCallbacks(
        batches=training_batches,
        planned_steps=planned_steps,
        build_task_runtime=build_task_runtime,
        loss=loss,
        save_stage=save_stage,
        evaluate_stage=evaluate_stage,
        probe_step=probe_step,
        task_started=(
            trace_controller.on_task_started
            if trace_controller is not None
            else None
        ),
        after_backward=lambda context: (
            context.method_data["feature_collector"].set_attention_mask(None)
            if "feature_collector" in context.method_data
            else None
        ),
    )
    engine = ContinualEngine(
        tasks=tasks,
        strategy=strategy,
        callbacks=callbacks,
        accumulation=config.trainer.gradient_accumulation_steps,
        epochs=config.trainer.epochs,
        model=model,
    )
    feature_collector = restore_feature_collector(
        config.method.name,
        restored_runtime_state,
        force=trace_enabled or _endpoint_probe_enabled(config),
    )
    if trace_enabled and feature_collector is None:
        feature_collector = HistoricalFeatureCollector(256)
    if feature_collector is not None:
        engine.context.method_data["feature_collector"] = feature_collector
        if trace_controller is not None:
            trace_controller.bind_feature_collector(feature_collector)
    if config.method.name == "ewc":

        def estimate_fisher(task_name: str) -> EwcState:
            return estimate_diagonal_fisher(
                model,
                train_loaders[task_name],
                engine.context.optimizer,
                sample_budget=config.method.fisher_samples,
                device=_model_input_device(model),
            )

        engine.context.method_data["fisher_estimator"] = estimate_fisher
    if config.method.name in {"replay", "replay_5pct"}:
        engine.context.method_data["replay_candidates"] = lambda task: (
            train_loaders[task].dataset[index]
            for index in range(len(train_loaders[task].dataset))
        )
    if config.method.name == "inflora":
        engine.context.method_data["total_tasks"] = len(tasks)
        engine.context.method_data.setdefault("auxiliary_forwards", 0)

        def collect_task_features(task_name: str, phase: str) -> dict[str, np.ndarray]:
            features, forwards = collect_masked_task_features(
                model,
                train_loaders[task_name].dataset,
                replay_collate,
                batch_size=config.trainer.micro_batch_size,
                sample_budget=config.method.inflora_feature_samples,
                device=_model_input_device(model),
            )
            engine.context.method_data["auxiliary_forwards"] += forwards
            engine.context.method_data.setdefault("inflora_feature_passes", []).append(
                {"task": task_name, "phase": phase, "forwards": forwards}
            )
            return features

        engine.context.method_data["task_feature_collector"] = collect_task_features
    engine.context.method_data.update(restored_runtime_state)
    engine.context.sequence_optimizer_step = resume.sequence_optimizer_step
    engine.run(start_task_index=resume.next_task_index)
    if trace_controller is not None:
        trace_root = store.root / "probes"
        if trace_controller.steps.rows:
            trace_controller.write(trace_root)
        elif not (
            (trace_root / "task2_steps.parquet").is_file()
            and (trace_root / "layers.parquet").is_file()
            and (trace_root / "probe_manifest.json").is_file()
        ):
            raise RuntimeError("mechanism run completed without trace artifacts")
    probes.write(store.root / "probes" / "steps.parquet")
    stage_probes.write(store.root / "probes" / "stages.parquet")
    if config.experiment.stage_evaluation:
        write_score_matrix(
            store.root / "metrics" / "task_score_matrix.csv", tasks, score_matrix
        )
        store.finalize()
    else:
        store.finalize(status="trained")
    print(store.root)
    return 0
