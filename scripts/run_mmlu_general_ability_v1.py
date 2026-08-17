#!/usr/bin/env python3
"""Run the isolated Qwen3-8B MMLU collateral-damage evaluation."""

import argparse
import hashlib
import json
import os
import subprocess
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
from sfor_cl.runtime.mmlu_experiments import (
    MMLU_METHODS,
    MMLU_NAMESPACE,
    build_mmlu_jobs,
    completed_result_matches,
    discover_mmlu_checkpoints,
)


SOURCE_URL = "https://people.eecs.berkeley.edu/~hendrycks/data.tar"
SOURCE_COMMIT = "4450500f923c49f1fb1dd3d99108a0bd9717b660"
EXPECTED_ARCHIVE_BYTES = 166_184_960
EXPECTED_TEST_ROWS = 14_042


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
        payload = path.read_bytes()
        content_digest.update(subject.encode("ascii") + b"\0" + payload)
        subject_rows[subject] = sum(1 for item in examples if item.subject == subject)
    manifest: dict[str, Any] = {
        "namespace": MMLU_NAMESPACE,
        "source_url": SOURCE_URL,
        "source_repository_commit": SOURCE_COMMIT,
        "archive_bytes": archive_path.stat().st_size,
        "archive_sha256": sha256_file(archive_path),
        "test_content_sha256": content_digest.hexdigest(),
        "test_rows": len(examples),
        "subjects": subject_rows,
        "split": "test_only",
        "few_shot_examples": 0,
    }
    manifest["manifest_hash"] = _canonical_hash(manifest)
    return manifest


def _canonical_hash(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def _git_identity() -> dict[str, str]:
    def read(*args: str) -> str:
        result = subprocess.run(
            ["git", *args], check=True, capture_output=True, text=True
        )
        return result.stdout.strip()

    try:
        return {
            "commit": read("rev-parse", "HEAD"),
            "tree": read("write-tree"),
        }
    except (OSError, subprocess.CalledProcessError):
        return {"commit": "unavailable", "tree": "unavailable"}


def _contract(job: Any, asset_manifest: dict[str, Any], code: dict[str, str]) -> dict[str, Any]:
    checkpoint = job.checkpoint
    source: dict[str, Any]
    if checkpoint is None:
        source = {"kind": "base", "checkpoint_sha256": None}
    else:
        weights = checkpoint.adapter_path / "adapter_model.safetensors"
        config = checkpoint.adapter_path / "adapter_config.json"
        source = {
            "kind": "final_cl_adapter",
            "method": checkpoint.method,
            "seed": checkpoint.seed,
            "order": "order_1",
            "source_cell": str(checkpoint.source_cell.resolve()),
            "checkpoint_sha256": sha256_file(weights),
            "adapter_config_sha256": sha256_file(config),
        }
    return {
        "namespace": MMLU_NAMESPACE,
        "model": "qwen3_8b_base",
        "asset_manifest_hash": asset_manifest["manifest_hash"],
        "evaluation": "zero_shot_abcd_single_token_conditional_logprob",
        "temperature": 0.0,
        "source": source,
        "code": code,
    }


def _aggregate(output_root: Path) -> dict[str, Any]:
    base_metrics = json.loads(
        (output_root / "qwen3_8b_base-before_cl" / "metrics.json").read_text(
            encoding="utf-8"
        )
    )
    base_score = float(base_metrics["micro_accuracy"])
    methods: dict[str, Any] = {}
    for method in MMLU_METHODS:
        cells = []
        scores = []
        for seed in (42, 2026, 38):
            path = output_root / f"{method}-order_1-s{seed}" / "metrics.json"
            metrics = json.loads(path.read_text(encoding="utf-8"))
            score = float(metrics["micro_accuracy"])
            cells.append({"seed": seed, "micro_accuracy": score})
            scores.append(score)
        methods[method] = {
            **summarize_mmlu_scores(scores, base_score),
            "cells": cells,
        }
    summary = {
        "namespace": MMLU_NAMESPACE,
        "model": "qwen3_8b_base",
        "order": "order_1",
        "base_micro_accuracy": base_score,
        "methods": methods,
    }
    _atomic_json(output_root / "summary.json", summary)
    return summary


def run(args: argparse.Namespace) -> int:
    if not args.archive.is_file():
        raise FileNotFoundError(args.archive)
    output_root: Path = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    asset_manifest = build_asset_manifest(args.asset_root, args.archive)
    _atomic_json(output_root / "asset_manifest.json", asset_manifest)
    examples = load_mmlu_test_examples(args.asset_root)
    checkpoints = discover_mmlu_checkpoints(args.source_root)
    jobs = build_mmlu_jobs(checkpoints)
    code = _git_identity()
    if args.dry_run:
        print(json.dumps({"jobs": [job.cell_id for job in jobs]}, indent=2))
        return 0
    for position, job in enumerate(jobs, start=1):
        cell_root = output_root / job.cell_id
        contract = _contract(job, asset_manifest, code)
        if completed_result_matches(cell_root, contract):
            print(f"[{position}/{len(jobs)}] skip complete {job.cell_id}", flush=True)
            continue
        cell_root.mkdir(parents=True, exist_ok=True)
        started = time.time()
        manifest = {
            "status": "running",
            "cell_id": job.cell_id,
            "contract": contract,
            "started_at_unix": started,
        }
        _atomic_json(cell_root / "manifest.json", manifest)
        print(f"[{position}/{len(jobs)}] start {job.cell_id}", flush=True)
        try:
            adapter = job.checkpoint.adapter_path if job.checkpoint else None
            model, tokenizer, load_audit = load_qwen3_8b(args.model_path, adapter)
            metrics = evaluate_mmlu_model(
                model,
                tokenizer,
                examples,
                batch_size=args.batch_size,
                predictions_path=cell_root / "predictions.jsonl",
            )
            metrics["load_audit"] = load_audit
            _atomic_json(cell_root / "metrics.json", metrics)
            manifest.update(
                {
                    "status": "complete",
                    "completed_at_unix": time.time(),
                    "micro_accuracy": metrics["micro_accuracy"],
                }
            )
            _atomic_json(cell_root / "manifest.json", manifest)
            print(
                f"[{position}/{len(jobs)}] complete {job.cell_id} "
                f"accuracy={float(metrics['micro_accuracy']):.6f}",
                flush=True,
            )
            del model, tokenizer
            import torch

            torch.cuda.empty_cache()
        except BaseException as exc:
            manifest.update(
                {
                    "status": "failed",
                    "failed_at_unix": time.time(),
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )
            _atomic_json(cell_root / "manifest.json", manifest)
            raise
    summary = _aggregate(output_root)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


if __name__ == "__main__":
    sys.exit(run(parse_args(sys.argv[1:])))
