import json
import random
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from sfor_cl.config.schema import RootConfig, TaskConfig
from sfor_cl.data.formatters import FormattedExample, format_task
from sfor_cl.evaluation.evaluator import write_predictions, write_score_matrix
from sfor_cl.evaluation.metrics import class_accuracy, rouge_l_f1
from sfor_cl.evaluation.parsers import parse_choice, parse_numeric_answer
from sfor_cl.methods.ewc import EwcState
from sfor_cl.methods.registry import create_method
from sfor_cl.models.adapters import iter_peft_lora_handles
from sfor_cl.models.factory import load_model_and_tokenizer
from sfor_cl.probes.recorder import ProbeRecorder
from sfor_cl.runtime.manifest import RunStore, stable_run_id
from sfor_cl.subspaces.features import HistoricalFeatureCollector
from sfor_cl.training.checkpoint import save_torch_checkpoint
from sfor_cl.training.engine import ContinualEngine, EngineCallbacks
from sfor_cl.training.optimizer import build_adamw
from sfor_cl.training.scheduler import (
    ConstantScheduler,
    build_linear_scheduler,
    optimizer_step_count,
)


def preflight_assets(config: RootConfig) -> None:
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


class _TokenizedRows:
    def __init__(
        self, rows: Any, task: str, tokenizer: Any, max_length: int = 1024
    ) -> None:
        self.rows = rows
        self.task = task
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        example = format_task(self.task, dict(self.rows[index]))
        prompt = self.tokenizer(example.prompt, add_special_tokens=True)["input_ids"]
        target = self.tokenizer(
            example.target + self.tokenizer.eos_token, add_special_tokens=False
        )["input_ids"]
        input_ids = (prompt + target)[: self.max_length]
        prompt_length = min(len(prompt), len(input_ids))
        labels = [-100] * prompt_length + input_ids[prompt_length:]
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
) -> tuple[dict[str, Any], dict[str, Any]]:
    try:
        from datasets import load_from_disk
        from torch.utils.data import DataLoader
    except ImportError as exc:
        raise RuntimeError(
            "Install the project ML dependencies before training"
        ) from exc
    train_loaders: dict[str, Any] = {}
    test_rows: dict[str, Any] = {}
    for task in config.benchmark.tasks:
        root = Path("data/prepared") / task.name
        train = load_from_disk(root / "train")
        test_rows[task.name] = load_from_disk(root / "test")
        dataset = _TokenizedRows(train, task.name, tokenizer)
        generator = __import__("torch").Generator().manual_seed(config.seed)
        train_loaders[task.name] = DataLoader(
            dataset,
            batch_size=config.trainer.micro_batch_size,
            shuffle=True,
            generator=generator,
            collate_fn=_collate(tokenizer),
        )
    return train_loaders, test_rows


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
    labels = tuple(sorted(set(references)))
    return class_accuracy(predictions, references, labels)


def _evaluate_task(
    model: Any,
    tokenizer: Any,
    task: TaskConfig,
    rows: Any,
    max_new_tokens: int,
) -> tuple[float, list[dict[str, Any]], int]:
    import torch

    predictions: list[str] = []
    references: list[str] = []
    records: list[dict[str, Any]] = []
    model.eval()
    device = _model_input_device(model)
    with torch.inference_mode():
        for index, row in enumerate(rows):
            example: FormattedExample = format_task(task.name, dict(row))
            encoded = tokenizer(example.prompt, return_tensors="pt").to(device)
            output = model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
            generated = output[0, encoded["input_ids"].shape[1] :]
            prediction = tokenizer.decode(generated, skip_special_tokens=True).strip()
            predictions.append(prediction)
            references.append(example.target)
            records.append(
                {
                    "index": index,
                    "task": task.name,
                    "prediction": prediction,
                    "reference": example.target,
                }
            )
    model.train()
    score, failures = _score_predictions(task, predictions, references)
    return score, records, failures


def run_experiment(config: RootConfig) -> int:
    preflight_assets(config)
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
    model, tokenizer = load_model_and_tokenizer(config.model, config.method)
    if torch.cuda.is_available() and not hasattr(model, "hf_device_map"):
        model.to("cuda")
    train_loaders, test_rows = _load_splits(config, tokenizer)
    strategy: Any = create_method(config.method.name, config.method)
    optimizer = build_adamw(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        config.trainer,
    )
    total_steps = sum(
        optimizer_step_count(
            len(loader),
            config.trainer.epochs,
            config.trainer.gradient_accumulation_steps,
        )
        for loader in train_loaders.values()
    )
    scheduler = (
        build_linear_scheduler(optimizer, total_steps)
        if config.trainer.scheduler == "linear"
        else ConstantScheduler()
    )
    run_config = asdict(config)
    store = RunStore(
        Path(config.experiment.output_root), stable_run_id(run_config), run_config
    )
    store.initialize()
    tasks = tuple(task.name for task in config.benchmark.tasks)
    score_matrix = np.full((len(tasks), len(tasks)), np.nan, dtype=np.float64)
    task_specs = {task.name: task for task in config.benchmark.tasks}
    probes = ProbeRecorder()

    def loss(task: str, batch: dict[str, Any]) -> Any:
        del task
        device = _model_input_device(model)
        moved = {name: value.to(device) for name, value in batch.items()}
        return model(**moved).loss

    def save_stage(context: Any) -> None:
        payload = {"optimizer_step": context.optimizer_step}
        if hasattr(strategy, "rank_events"):
            payload["rank_events"] = strategy.rank_events
        store.write_stage(context.task_index, context.task_name, payload)
        stage = store.root / "stages" / f"stage_{context.task_index + 1:02d}"
        model.save_pretrained(stage / "adapter")
        save_torch_checkpoint(
            stage / "training_state.pt",
            {
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "method": strategy.state_dict(),
            },
        )

    def evaluate_stage(context: Any) -> None:
        for task_index in range(context.task_index + 1):
            name = tasks[task_index]
            score, records, failures = _evaluate_task(
                model,
                tokenizer,
                task_specs[name],
                test_rows[name],
                config.evaluation.max_new_tokens,
            )
            score_matrix[context.task_index, task_index] = score
            for record in records:
                record["parse_failures_in_task"] = failures
            write_predictions(
                store.root
                / "predictions"
                / f"stage_{context.task_index + 1:02d}_{name}.jsonl",
                records,
            )

    def probe_step(context: Any) -> None:
        handles = list(iter_peft_lora_handles(model))
        if not handles:
            return
        a_norm = torch.sqrt(
            sum(handle.a.detach().float().square().sum() for handle in handles)
        )
        b_norm = torch.sqrt(
            sum(handle.b.detach().float().square().sum() for handle in handles)
        )
        violations = getattr(strategy, "last_wrp_violations", {})
        probes.record(
            task=context.task_name,
            stage=context.task_index + 1,
            optimizer_step=context.optimizer_step,
            learning_rate=optimizer.param_groups[0]["lr"],
            a_norm=float(a_norm.item()),
            b_norm=float(b_norm.item()),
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
        batches=lambda task: train_loaders[task],
        loss=loss,
        save_stage=save_stage,
        evaluate_stage=evaluate_stage,
        probe_step=probe_step,
    )
    engine = ContinualEngine(
        tasks=tasks,
        strategy=strategy,
        optimizer=optimizer,
        scheduler=scheduler,
        callbacks=callbacks,
        accumulation=config.trainer.gradient_accumulation_steps,
        epochs=config.trainer.epochs,
        model=model,
    )
    if config.method.name in {"sfor", "mature_sfor", "base_svd"}:
        engine.context.method_data["feature_collector"] = HistoricalFeatureCollector(
            256
        )
    if config.method.name == "ewc":

        def estimate_fisher(task_name: str) -> EwcState:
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
                name: parameter.detach().cpu().float().numpy()
                for name, parameter in tracked.items()
            }
            batches = 0
            model.eval()
            for batch in train_loaders[task_name]:
                if batches >= 200:
                    break
                optimizer.zero_grad()
                device = _model_input_device(model)
                output = model(
                    **{name: value.to(device) for name, value in batch.items()}
                )
                output.loss.backward()
                for name, parameter in tracked.items():
                    if parameter.grad is not None:
                        fisher[name] += parameter.grad.detach().cpu().float().square()
                batches += 1
            model.train()
            if batches == 0:
                raise RuntimeError("cannot estimate Fisher from an empty task")
            return EwcState(
                means=means,
                fisher={
                    name: (value / batches).numpy() for name, value in fisher.items()
                },
            )

        engine.context.method_data["fisher_estimator"] = estimate_fisher
    engine.run()
    probes.write(store.root / "probes" / "steps.parquet")
    write_score_matrix(
        store.root / "metrics" / "task_score_matrix.csv", tasks, score_matrix
    )
    store.finalize()
    print(store.root)
    return 0
