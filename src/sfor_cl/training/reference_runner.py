import gc
import random
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from sfor_cl.config.schema import RootConfig
from sfor_cl.evaluation.evaluator import write_predictions, write_reference_scores
from sfor_cl.models.factory import load_model_and_tokenizer
from sfor_cl.runtime.manifest import RunStore, stable_run_id
from sfor_cl.training.optimizer import build_adamw
from sfor_cl.training.scheduler import (
    ConstantScheduler,
    build_linear_scheduler,
    optimizer_step_count,
)


def _train_reference(model: Any, loader: Any, config: RootConfig) -> int:
    from sfor_cl.training.runner import _model_input_device, batched_rows

    optimizer = build_adamw(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        config.trainer,
    )
    total_steps = optimizer_step_count(
        len(loader),
        config.trainer.epochs,
        config.trainer.gradient_accumulation_steps,
    )
    scheduler = (
        build_linear_scheduler(optimizer, total_steps)
        if config.trainer.scheduler == "linear"
        else ConstantScheduler()
    )
    completed = 0
    model.train()
    for _ in range(config.trainer.epochs):
        for group in batched_rows(loader, config.trainer.gradient_accumulation_steps):
            optimizer.zero_grad()
            for batch in group:
                device = _model_input_device(model)
                moved = {name: value.to(device) for name, value in batch.items()}
                (model(**moved).loss / len(group)).backward()
            optimizer.step()
            scheduler.step()
            completed += 1
    return completed


def _evaluate_reference(
    model: Any,
    tokenizer: Any,
    config: RootConfig,
    task_index: int,
    test_rows: dict[str, Any],
    store: RunStore,
    label: str,
) -> float:
    from sfor_cl.training.runner import _evaluate_task

    task = config.benchmark.tasks[task_index]
    score, records, failures = _evaluate_task(
        model,
        tokenizer,
        task,
        test_rows[task.name],
        config.evaluation.max_new_tokens,
        config.evaluation.batch_size,
        config.evaluation.decoding,
        config.benchmark.prompt_template,
    )
    for record in records:
        record["parse_failures_in_task"] = failures
    write_predictions(
        store.root / "predictions" / f"{label}_{task.name}.jsonl", records
    )
    return score


def run_reference_experiment(config: RootConfig) -> int:
    import torch
    from torch.utils.data import ConcatDataset, DataLoader

    from sfor_cl.training.runner import _collate, _load_splits

    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    run_config = asdict(config)
    store = RunStore(
        Path(config.experiment.output_root), stable_run_id(run_config), run_config
    )
    store.initialize()
    tasks = tuple(task.name for task in config.benchmark.tasks)
    scores = np.empty(len(tasks), dtype=np.float64)
    per_task = config.method.name in {"per_task_ft", "per_task_lora"}

    if per_task:
        train_loaders: dict[str, Any] | None = None
        test_rows: dict[str, Any] | None = None
        for task_index, task_name in enumerate(tasks):
            model, tokenizer = load_model_and_tokenizer(
                config.model, config.method, config.trainer.precision
            )
            if train_loaders is None or test_rows is None:
                train_loaders, test_rows, _ = _load_splits(config, tokenizer)
            steps = _train_reference(model, train_loaders[task_name], config)
            scores[task_index] = _evaluate_reference(
                model,
                tokenizer,
                config,
                task_index,
                test_rows,
                store,
                "single_task",
            )
            store.write_stage(
                task_index,
                task_name,
                {"execution_mode": "per_task", "optimizer_steps": steps},
            )
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()
        reference_type = (
            "single_task_full"
            if config.method.name == "per_task_ft"
            else "single_task_lora"
        )
    else:
        model, tokenizer = load_model_and_tokenizer(
            config.model, config.method, config.trainer.precision
        )
        train_loaders, test_rows, _ = _load_splits(config, tokenizer)
        combined = ConcatDataset([train_loaders[task].dataset for task in tasks])
        generator = torch.Generator().manual_seed(config.seed)
        loader = DataLoader(
            combined,
            batch_size=config.trainer.micro_batch_size,
            shuffle=True,
            generator=generator,
            collate_fn=_collate(tokenizer),
        )
        steps = _train_reference(model, loader, config)
        for task_index in range(len(tasks)):
            scores[task_index] = _evaluate_reference(
                model,
                tokenizer,
                config,
                task_index,
                test_rows,
                store,
                "joint",
            )
        store.write_stage(
            0,
            "joint",
            {"execution_mode": "joint", "optimizer_steps": steps},
        )
        reference_type = "joint_full" if config.method.name == "mtl" else "joint_lora"
    write_reference_scores(
        store.root / "metrics" / "reference_scores.csv",
        tasks,
        scores,
        reference_type=reference_type,
    )
    store.finalize()
    print(store.root)
    return 0
