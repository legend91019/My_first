#!/usr/bin/env python3
"""Evaluate Qwen3-8B O-LoRA hard protection on zero-shot MMLU."""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from sfor_cl.evaluation.mmlu import (
    MMLU_SUBJECTS,
    load_mmlu_test_examples,
    summarize_mmlu_scores,
)
from sfor_cl.evaluation.mmlu_runner import evaluate_mmlu_model, load_qwen3_8b
from sfor_cl.runtime.mmlu_bsr_experiments import (
    MMLU_BSR_SEEDS,
    MMLU_HARD_NAMESPACE,
    discover_hard_protection_mmlu_checkpoints,
)
from sfor_cl.runtime.mmlu_experiments import (
    MMLUCheckpoint,
    completed_result_matches,
    read_deployment_identity,
)

SOURCE_URL = "https://people.eecs.berkeley.edu/~hendrycks/data.tar"
SOURCE_COMMIT = "4450500f923c49f1fb1dd3d99108a0bd9717b660"
EXPECTED_ARCHIVE_BYTES = 166_184_960
EXPECTED_TEST_ROWS = 14_042


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_hash(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_asset_manifest(asset_root: Path, archive_path: Path) -> dict[str, Any]:
    if archive_path.stat().st_size != EXPECTED_ARCHIVE_BYTES:
        raise ValueError(
            f"MMLU archive size is {archive_path.stat().st_size}, "
            f"expected {EXPECTED_ARCHIVE_BYTES}"
        )
    examples = load_mmlu_test_examples(asset_root)
    if len(examples) != EXPECTED_TEST_ROWS:
        raise ValueError(
            f"MMLU test rows are {len(examples)}, expected {EXPECTED_TEST_ROWS}"
        )
    content_digest = hashlib.sha256()
    subject_rows: dict[str, int] = {}
    for subject in MMLU_SUBJECTS:
        path = asset_root / "test" / f"{subject}_test.csv"
        content_digest.update(subject.encode("ascii") + b"\0" + path.read_bytes())
        subject_rows[subject] = sum(1 for item in examples if item.subject == subject)
    manifest: dict[str, Any] = {
        "namespace": MMLU_HARD_NAMESPACE,
        "source_url": SOURCE_URL,
        "source_repository_commit": SOURCE_COMMIT,
        "archive_bytes": archive_path.stat().st_size,
        "archive_sha256": _sha256_file(archive_path),
        "test_content_sha256": content_digest.hexdigest(),
        "test_rows": len(examples),
        "subjects": subject_rows,
        "split": "test_only",
        "few_shot_examples": 0,
    }
    manifest["manifest_hash"] = _canonical_hash(manifest)
    return manifest


def _contract(
    checkpoint: MMLUCheckpoint | None,
    asset_manifest: dict[str, Any],
    code: dict[str, str],
) -> dict[str, Any]:
    if checkpoint is None:
        source: dict[str, Any] = {"kind": "base", "checkpoint_sha256": None}
    else:
        weights = checkpoint.adapter_path / "adapter_model.safetensors"
        config = checkpoint.adapter_path / "adapter_config.json"
        source = {
            "kind": "final_cl_adapter",
            "method": checkpoint.method,
            "seed": checkpoint.seed,
            "order": "order_1",
            "source_cell": str(checkpoint.source_cell.resolve()),
            "checkpoint_sha256": _sha256_file(weights),
            "adapter_config_sha256": _sha256_file(config),
        }
    return {
        "namespace": MMLU_HARD_NAMESPACE,
        "model": "qwen3_8b_base",
        "asset_manifest_hash": asset_manifest["manifest_hash"],
        "evaluation": "zero_shot_abcd_single_token_conditional_logprob",
        "temperature": 0.0,
        "source": source,
        "code": code,
    }


def _completed_score(cell_root: Path, contract: dict[str, Any]) -> float | None:
    if not completed_result_matches(cell_root, contract):
        return None
    try:
        score = float(
            json.loads((cell_root / "metrics.json").read_text(encoding="utf-8"))[
                "micro_accuracy"
            ]
        )
    except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError):
        return None
    return score if score == score and abs(score) != float("inf") else None


def _evaluate_cell(
    *,
    cell_id: str,
    cell_root: Path,
    checkpoint: MMLUCheckpoint | None,
    contract: dict[str, Any],
    model_path: Path,
    examples: tuple,
    batch_size: int,
) -> float:
    completed = _completed_score(cell_root, contract)
    if completed is not None:
        print(f"skip complete {cell_id}", flush=True)
        return completed
    manifest = {
        "status": "running",
        "cell_id": cell_id,
        "contract": contract,
        "started_at_unix": time.time(),
    }
    _write_json(cell_root / "manifest.json", manifest)
    print(f"start {cell_id}", flush=True)
    try:
        adapter = checkpoint.adapter_path if checkpoint else None
        model, tokenizer, load_audit = load_qwen3_8b(model_path, adapter)
        metrics = evaluate_mmlu_model(
            model,
            tokenizer,
            examples,
            batch_size=batch_size,
            predictions_path=cell_root / "predictions.jsonl",
        )
        metrics["load_audit"] = load_audit
        _write_json(cell_root / "metrics.json", metrics)
        score = float(metrics["micro_accuracy"])
        manifest.update(
            {
                "status": "complete",
                "completed_at_unix": time.time(),
                "micro_accuracy": score,
            }
        )
        _write_json(cell_root / "manifest.json", manifest)
        print(f"complete {cell_id} accuracy={score:.6f}", flush=True)
        del model, tokenizer
        import torch

        torch.cuda.empty_cache()
        return score
    except BaseException as exc:
        manifest.update(
            {
                "status": "failed",
                "failed_at_unix": time.time(),
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
        )
        _write_json(cell_root / "manifest.json", manifest)
        raise


def run(args: argparse.Namespace) -> int:
    checkpoints = discover_hard_protection_mmlu_checkpoints(args.source_root)
    if args.dry_run:
        print(
            json.dumps(
                {
                    "namespace": MMLU_HARD_NAMESPACE,
                    "model": "qwen3_8b_base",
                    "jobs": [
                        f"{checkpoint.method}-order_1-s{checkpoint.seed}"
                        for checkpoint in checkpoints
                    ],
                    "batch_size": args.batch_size,
                },
                indent=2,
            )
        )
        return 0
    if not args.archive.is_file():
        raise FileNotFoundError(args.archive)
    asset_manifest = build_asset_manifest(args.asset_root, args.archive)
    examples = load_mmlu_test_examples(args.asset_root)
    deployment = read_deployment_identity(args.deployment_record)
    args.output_root.mkdir(parents=True, exist_ok=True)
    _write_json(args.output_root / "asset_manifest.json", asset_manifest)
    base_contract = _contract(None, asset_manifest, deployment)
    base_cell = args.base_root / "qwen3_8b_base-before_cl"
    base_score = _completed_score(base_cell, base_contract)
    if base_score is None:
        if not args.evaluate_base_if_missing:
            raise FileNotFoundError(
                "missing exact-contract Qwen3-8B Base MMLU result; rerun with "
                "--evaluate-base-if-missing"
            )
        base_cell.mkdir(parents=True, exist_ok=True)
        base_score = _evaluate_cell(
            cell_id="qwen3_8b_base-before_cl",
            cell_root=base_cell,
            checkpoint=None,
            contract=base_contract,
            model_path=args.model_path,
            examples=examples,
            batch_size=args.batch_size,
        )
    scores: list[float] = []
    for position, checkpoint in enumerate(checkpoints, start=1):
        cell_id = f"olora_hard_only-order_1-s{checkpoint.seed}"
        cell_root = args.output_root / cell_id
        contract = _contract(checkpoint, asset_manifest, deployment)
        score = _evaluate_cell(
            cell_id=cell_id,
            cell_root=cell_root,
            checkpoint=checkpoint,
            contract=contract,
            model_path=args.model_path,
            examples=examples,
            batch_size=args.batch_size,
        )
        scores.append(score)
        print(f"[{position}/3] recorded {cell_id}", flush=True)
    summary = {
        "namespace": MMLU_HARD_NAMESPACE,
        "model": "qwen3_8b_base",
        "order": "order_1",
        "base_micro_accuracy": base_score,
        "method": "olora_hard_only",
        "result": summarize_mmlu_scores(scores, base_score),
        "cells": [
            {"seed": seed, "micro_accuracy": score}
            for seed, score in zip(MMLU_BSR_SEEDS, scores, strict=True)
        ],
    }
    _write_json(args.output_root / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--asset-root", "--mmlu-root", dest="asset_root", type=Path, required=True
    )
    parser.add_argument("--archive", type=Path)
    parser.add_argument(
        "--source-root", "--runs-root", dest="source_root", type=Path, required=True
    )
    parser.add_argument("--base-root", type=Path)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--model-path", "--model-root", dest="model_path", type=Path, required=True
    )
    parser.add_argument("--deployment-record", type=Path)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--evaluate-base-if-missing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.archive is None:
        args.archive = args.asset_root / "data.tar"
    if args.base_root is None:
        args.base_root = args.output_root.parent / "mmlu_base"
    if args.deployment_record is None:
        args.deployment_record = args.source_root / "DEPLOYMENT.json"
    return args


if __name__ == "__main__":
    sys.exit(run(parse_args(sys.argv[1:])))
