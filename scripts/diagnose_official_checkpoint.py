"""Evaluate one immutable v2 Seq-LoRA checkpoint under three test protocols."""

import argparse
import json
import time
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from typing import Any

from sfor_cl.config.presets import compose_paper_config
from sfor_cl.data.official import (
    OFFICIAL_BENCHMARK_V2,
    OFFICIAL_DATA_ROOT,
    OFFICIAL_PROMPT_QWEN_ENHANCED,
    load_official_rows,
    verify_official_asset,
)
from sfor_cl.evaluation.evaluator import write_predictions
from sfor_cl.methods.registry import create_method
from sfor_cl.models.factory import load_model_and_tokenizer
from sfor_cl.runtime.manifest import RunStore, atomic_json
from sfor_cl.training.checkpoint import load_latest_stage
from sfor_cl.training.runner import _evaluate_task


@dataclass(frozen=True, slots=True)
class DiagnosticSetting:
    name: str
    decoding: str
    test_samples: int


@dataclass(frozen=True, slots=True)
class SourceRun:
    root: Path
    seed: int
    model: str
    order: str
    tasks: tuple[str, ...]
    checkpoint: Path
    checkpoint_sha256: str
    resolved_config: dict[str, Any]


DIAGNOSTIC_SETTINGS = (
    DiagnosticSetting(
        "constrained_200", "manifest_option_constrained_greedy", 200
    ),
    DiagnosticSetting("free_200", "free_greedy", 200),
    DiagnosticSetting("free_7600", "free_greedy", 7_600),
)


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def load_source_run(run_root: Path) -> SourceRun:
    manifest = _read_json(run_root / "manifest.json")
    if manifest.get("status") != "complete":
        raise ValueError("source run is not complete")
    config = _read_json(run_root / "resolved_config.yaml")
    benchmark = config.get("benchmark", {})
    method = config.get("method", {})
    model = config.get("model", {})
    if benchmark.get("name") != OFFICIAL_BENCHMARK_V2:
        raise ValueError("diagnostic source must use the v2 benchmark")
    if method.get("name") != "seq_lora":
        raise ValueError("diagnostic source must be a Seq-LoRA run")
    tasks = tuple(task.get("name") for task in benchmark.get("tasks", ()))
    expected_tasks = ("dbpedia", "amazon", "yahoo", "agnews")
    if tasks != expected_tasks:
        raise ValueError("diagnostic source must be Order-1 with four tasks")
    checkpoint = run_root / "stages" / "stage_04" / "training_state.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"missing final checkpoint: {checkpoint}")
    return SourceRun(
        run_root,
        int(config.get("seed")),
        str(model.get("alias")),
        str(benchmark.get("order")),
        tasks,
        checkpoint,
        _sha256(checkpoint),
        config,
    )


def summarize_setting(task_results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    rows = sum(int(result["rows"]) for result in task_results.values())
    if rows <= 0:
        raise ValueError("diagnostic setting has no prediction rows")
    correct = sum(
        float(result["score"]) * int(result["rows"])
        for result in task_results.values()
    )
    illegal = sum(
        int(result["illegal_labels"]) for result in task_results.values()
    )
    return {
        "accuracy": correct / rows,
        "illegal_labels": illegal,
        "rows": rows,
        "illegal_label_rate": illegal / rows,
    }


def _default_output(source: SourceRun) -> Path:
    return (
        Path("runs")
        / "faithful_standard_cl_v3_diagnostics"
        / f"{source.root.name}-{source.checkpoint_sha256[:12]}"
    )


def run_diagnostic(source: SourceRun, output_root: Path | None = None) -> Path:
    import torch

    verify_official_asset(OFFICIAL_DATA_ROOT)
    output = output_root or _default_output(source)
    output.mkdir(parents=True, exist_ok=False)
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "status": "running",
        "source_run": str(source.root.resolve()),
        "source_checkpoint": str(source.checkpoint.resolve()),
        "source_checkpoint_sha256": source.checkpoint_sha256,
        "prompt_template": OFFICIAL_PROMPT_QWEN_ENHANCED,
        "scoring": "official_exact_match",
        "settings": {},
    }
    atomic_json(output / "manifest.json", manifest)

    config = compose_paper_config(
        [
            f"model={source.model}",
            f"benchmark={OFFICIAL_BENCHMARK_V2}",
            "benchmark.order=order_1",
            "method=seq_lora",
            f"seed={source.seed}",
        ]
    )
    model, tokenizer = load_model_and_tokenizer(
        config.model, config.method, config.trainer.precision
    )
    if torch.cuda.is_available() and not hasattr(model, "hf_device_map"):
        model.to("cuda")
    strategy = create_method("seq_lora", config.method, seed=config.seed)
    source_store = RunStore(
        source.root.parent, source.root.name, source.resolved_config
    )
    resume = load_latest_stage(model, strategy, source_store)
    if resume.next_task_index != len(source.tasks):
        raise RuntimeError("source checkpoint did not restore all four stages")

    for setting in DIAGNOSTIC_SETTINGS:
        setting_started = time.perf_counter()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        task_results: dict[str, dict[str, Any]] = {}
        for task in config.benchmark.tasks:
            rows = load_official_rows(
                OFFICIAL_DATA_ROOT,
                task.name,
                "test",
                setting.test_samples,
            )
            exact_task = replace(
                task,
                metric="official_exact_match",
                test_samples=setting.test_samples,
            )
            task_started = time.perf_counter()
            score, records, failures = _evaluate_task(
                model,
                tokenizer,
                exact_task,
                rows,
                config.evaluation.max_new_tokens,
                config.evaluation.batch_size,
                setting.decoding,
                OFFICIAL_PROMPT_QWEN_ENHANCED,
            )
            task_wall = time.perf_counter() - task_started
            write_predictions(
                output
                / setting.name
                / "predictions"
                / f"{task.name}.jsonl",
                records,
            )
            task_results[task.name] = {
                "score": score,
                "rows": len(records),
                "illegal_labels": failures,
                "illegal_label_rate": failures / len(records),
                "wall_time_seconds": task_wall,
            }
            manifest["settings"][setting.name] = {
                "decoding": setting.decoding,
                "test_samples_per_task": setting.test_samples,
                "tasks": task_results,
                "status": "running",
            }
            atomic_json(output / "manifest.json", manifest)
        summary = summarize_setting(task_results)
        summary.update(
            {
                "wall_time_seconds": time.perf_counter() - setting_started,
                "peak_allocated_bytes": (
                    int(torch.cuda.max_memory_allocated())
                    if torch.cuda.is_available()
                    else 0
                ),
                "peak_reserved_bytes": (
                    int(torch.cuda.max_memory_reserved())
                    if torch.cuda.is_available()
                    else 0
                ),
            }
        )
        atomic_json(output / setting.name / "summary.json", summary)
        manifest["settings"][setting.name]["summary"] = summary
        manifest["settings"][setting.name]["status"] = "complete"
        atomic_json(output / "manifest.json", manifest)

    manifest["status"] = "complete"
    atomic_json(output / "manifest.json", manifest)
    return output


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("source_run", type=Path)
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args()
    source = load_source_run(args.source_run)
    output = run_diagnostic(source, args.output_root)
    print(output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
