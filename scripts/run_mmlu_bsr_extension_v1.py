#!/usr/bin/env python3
"""Run the isolated Qwen3-8B BSR MMLU collateral-damage evaluation."""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from sfor_cl.evaluation.mmlu import load_mmlu_test_examples, summarize_mmlu_scores
from sfor_cl.evaluation.mmlu_runner import evaluate_mmlu_model, load_qwen3_8b
from sfor_cl.runtime.mmlu_bsr_experiments import (
    MMLU_BSR_METHODS,
    MMLU_BSR_NAMESPACE,
    MMLU_BSR_SEEDS,
    discover_bsr_mmlu_checkpoints,
)
from sfor_cl.runtime.mmlu_experiments import read_deployment_identity

MMLU_SUBJECTS = tuple(
    path.stem.removesuffix("_test")
    for path in sorted((Path(__file__).parent.parent / "data").glob("*_test.csv"))
)
EXPECTED_ARCHIVE_BYTES = 166_184_960
EXPECTED_TEST_ROWS = 14_042


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_hash(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def _asset_manifest(asset_root: Path, archive: Path) -> dict[str, Any]:
    if archive.stat().st_size != EXPECTED_ARCHIVE_BYTES:
        raise ValueError("unexpected MMLU archive size")
    examples = load_mmlu_test_examples(asset_root)
    if len(examples) != EXPECTED_TEST_ROWS:
        raise ValueError(f"unexpected MMLU test rows: {len(examples)}")
    digest = hashlib.sha256()
    for subject in sorted({item.subject for item in examples}):
        digest.update(subject.encode("ascii") + b"\0")
        digest.update((asset_root / "test" / f"{subject}_test.csv").read_bytes())
    manifest: dict[str, Any] = {
        "namespace": MMLU_BSR_NAMESPACE,
        "source_url": "https://people.eecs.berkeley.edu/~hendrycks/data.tar",
        "source_repository_commit": "4450500f923c49f1fb1dd3d99108a0bd9717b660",
        "archive_bytes": archive.stat().st_size,
        "archive_sha256": _sha256(archive),
        "test_content_sha256": digest.hexdigest(),
        "test_rows": len(examples),
        "split": "test_only",
        "few_shot_examples": 0,
    }
    manifest["manifest_hash"] = _canonical_hash(manifest)
    return manifest


def _contract(
    job: Any,
    asset: dict[str, Any],
    deployment: dict[str, str],
    base_ref: dict[str, Any],
) -> dict[str, Any]:
    checkpoint = job
    weights = checkpoint.adapter_path / "adapter_model.safetensors"
    return {
        "namespace": MMLU_BSR_NAMESPACE,
        "model": "qwen3_8b_base",
        "asset_manifest_hash": asset["manifest_hash"],
        "evaluation": "zero_shot_abcd_single_token_conditional_logprob",
        "temperature": 0.0,
        "method": checkpoint.method,
        "seed": checkpoint.seed,
        "order": "order_1",
        "source_cell": str(checkpoint.source_cell.resolve()),
        "checkpoint_sha256": _sha256(weights),
        "base_reference": base_ref,
        "deployment": deployment,
    }


def run(args: argparse.Namespace) -> int:
    asset = _asset_manifest(args.asset_root, args.archive)
    examples = load_mmlu_test_examples(args.asset_root)
    checkpoints = discover_bsr_mmlu_checkpoints(args.source_root)
    deployment = read_deployment_identity(args.deployment_record)
    base_metrics_path = args.base_root / "qwen3_8b_base-before_cl" / "metrics.json"
    base_metrics = json.loads(base_metrics_path.read_text(encoding="utf-8"))
    base_score = float(base_metrics["micro_accuracy"])
    base_ref = {
        "namespace": "mmlu_general_ability_v1",
        "path": str(base_metrics_path.resolve()),
        "micro_accuracy": base_score,
    }
    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    _write_json(output_root / "asset_manifest.json", asset)
    if args.dry_run:
        print(
            json.dumps(
                {
                    "jobs": [
                        f"{item.method}-order_1-s{item.seed}" for item in checkpoints
                    ]
                },
                indent=2,
            )
        )
        return 0
    scores: dict[str, list[float]] = {method: [] for method in MMLU_BSR_METHODS}
    for position, checkpoint in enumerate(checkpoints, start=1):
        cell_id = f"{checkpoint.method}-order_1-s{checkpoint.seed}"
        cell_root = output_root / cell_id
        contract = _contract(checkpoint, asset, deployment, base_ref)
        manifest_path = cell_root / "manifest.json"
        metrics_path = cell_root / "metrics.json"
        if manifest_path.is_file() and metrics_path.is_file():
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (
                existing.get("status") == "complete"
                and existing.get("contract") == contract
            ):
                score = float(
                    json.loads(metrics_path.read_text(encoding="utf-8"))[
                        "micro_accuracy"
                    ]
                )
                scores[checkpoint.method].append(score)
                print(f"[{position}/6] skip complete {cell_id}", flush=True)
                continue
        _write_json(
            cell_root / "manifest.json",
            {
                "status": "running",
                "cell_id": cell_id,
                "contract": contract,
                "started_at_unix": time.time(),
            },
        )
        try:
            model, tokenizer, load_audit = load_qwen3_8b(
                args.model_path, checkpoint.adapter_path
            )
            metrics = evaluate_mmlu_model(
                model,
                tokenizer,
                examples,
                batch_size=args.batch_size,
                predictions_path=cell_root / "predictions.jsonl",
            )
            metrics["load_audit"] = load_audit
            _write_json(metrics_path, metrics)
            score = float(metrics["micro_accuracy"])
            scores[checkpoint.method].append(score)
            _write_json(
                cell_root / "manifest.json",
                {
                    "status": "complete",
                    "cell_id": cell_id,
                    "contract": contract,
                    "micro_accuracy": score,
                    "completed_at_unix": time.time(),
                },
            )
            print(f"[{position}/6] complete {cell_id} accuracy={score:.6f}", flush=True)
            del model, tokenizer
            import torch

            torch.cuda.empty_cache()
        except BaseException as exc:
            _write_json(
                cell_root / "manifest.json",
                {
                    "status": "failed",
                    "cell_id": cell_id,
                    "contract": contract,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "failed_at_unix": time.time(),
                },
            )
            raise
    summary = {
        "namespace": MMLU_BSR_NAMESPACE,
        "model": "qwen3_8b_base",
        "order": "order_1",
        "base_micro_accuracy": base_score,
        "methods": {
            method: {
                **summarize_mmlu_scores(values, base_score),
                "cells": [
                    {"seed": seed, "micro_accuracy": score}
                    for seed, score in zip(MMLU_BSR_SEEDS, values, strict=True)
                ],
            }
            for method, values in scores.items()
        },
    }
    _write_json(output_root / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--base-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--deployment-record", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


if __name__ == "__main__":
    sys.exit(run(parse_args(sys.argv[1:])))
