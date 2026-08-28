import hashlib
import json
import math
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from sfor_cl.models.adapters import iter_peft_lora_handles
from sfor_cl.probes.dataset import ProbeAssetManifest
from sfor_cl.probes.evaluator import (
    ProbeLogitAnchor,
    capture_probe_anchor,
    evaluate_probe,
)
from sfor_cl.probes.recorder import ProbeRecorder
from sfor_cl.probes.trace import (
    LayerFactorAnchor,
    aggregate_layer_traces,
    capture_factor_anchor,
    measure_layer_trace,
)
from sfor_cl.runtime.manifest import atomic_json


class MechanismTraceController:
    def __init__(
        self,
        *,
        model: Any,
        method: str,
        seed: int,
        trace_task_index: int,
        interval: int,
        probe_batches: Iterable[dict[str, Any]],
        option_token_paths: tuple[tuple[int, ...], ...],
        device: Any,
        probe_manifest: ProbeAssetManifest,
        free_generation_evaluator: Callable[[], float] | None = None,
        wrp_violations_getter: (
            Callable[[], dict[str, tuple[float, float]]] | None
        ) = None,
        feature_collector: Any | None = None,
    ) -> None:
        if trace_task_index <= 0:
            raise ValueError("mechanism tracing requires a historical task")
        if interval <= 0:
            raise ValueError("mechanism trace interval must be positive")
        self.model = model
        self.method = method
        self.seed = int(seed)
        self.trace_task_index = int(trace_task_index)
        self.interval = int(interval)
        self.probe_batches = tuple(probe_batches)
        if not self.probe_batches:
            raise ValueError("mechanism tracing requires probe batches")
        self.option_token_paths = option_token_paths
        self.device = device
        self.probe_manifest = probe_manifest
        self.free_generation_evaluator = free_generation_evaluator
        self.wrp_violations_getter = wrp_violations_getter
        self.feature_collector = feature_collector
        self.factor_anchors: dict[str, LayerFactorAnchor] = {}
        self.old_bases: dict[str, Any] = {}
        self.probe_anchor: ProbeLogitAnchor | None = None
        self.anchor_loss: float | None = None
        self.anchor_accuracy: float | None = None
        self.anchor_hash = ""
        self.steps = ProbeRecorder()
        self.layers = ProbeRecorder()
        self._recorded_steps: set[int] = set()

    def bind_feature_collector(self, collector: Any) -> None:
        self.feature_collector = collector

    def capture_task1_anchor(self, *, old_bases: dict[str, Any]) -> None:
        import torch

        handles = list(iter_peft_lora_handles(self.model))
        if not handles:
            raise RuntimeError("mechanism anchor found no LoRA layers")
        names = {handle.name for handle in handles}
        if set(old_bases) != names:
            missing = sorted(names - set(old_bases))
            extra = sorted(set(old_bases) - names)
            raise ValueError(
                "old-subspace layers differ from LoRA layers: "
                f"missing={missing}, extra={extra}"
            )
        self.factor_anchors = {
            handle.name: capture_factor_anchor(
                handle.a,
                handle.b,
                float(handle.layer.scaling[handle.adapter_name]),
            )
            for handle in handles
        }
        self.old_bases = {
            name: torch.as_tensor(basis).detach().float().cpu().contiguous()
            for name, basis in old_bases.items()
        }
        self.probe_anchor = capture_probe_anchor(
            self.model,
            self.probe_batches,
            device=self.device,
            feature_collector=self.feature_collector,
        )
        anchor_metrics = evaluate_probe(
            self.model,
            self.probe_batches,
            self.probe_anchor,
            device=self.device,
            option_token_paths=self.option_token_paths,
            feature_collector=self.feature_collector,
        )
        self.anchor_loss = anchor_metrics.loss
        self.anchor_accuracy = anchor_metrics.diagnostic_accuracy
        self.anchor_hash = self._compute_anchor_hash()

    def _anchor_tensors(self) -> tuple[dict[str, Any], dict[str, Any]]:
        import torch

        if self.probe_anchor is None or not self.factor_anchors:
            raise RuntimeError("Task-1 mechanism anchor has not been captured")
        tensors: dict[str, Any] = {}
        layer_names = sorted(self.factor_anchors)
        for index, name in enumerate(layer_names):
            anchor = self.factor_anchors[name]
            tensors[f"layer_{index:03d}_a"] = anchor.a.contiguous()
            tensors[f"layer_{index:03d}_b"] = anchor.b.contiguous()
            tensors[f"layer_{index:03d}_basis"] = self.old_bases[name].contiguous()
            tensors[f"layer_{index:03d}_meta"] = torch.tensor(
                [anchor.scaling, float(anchor.rank)], dtype=torch.float64
            )
        for index, (logits, targets) in enumerate(
            zip(self.probe_anchor.logits, self.probe_anchor.targets, strict=True)
        ):
            tensors[f"probe_{index:03d}_logits"] = logits.contiguous()
            tensors[f"probe_{index:03d}_targets"] = targets.contiguous()
        metadata = {
            "schema_version": "1",
            "method": self.method,
            "seed": str(self.seed),
            "probe_manifest_hash": self.probe_manifest.manifest_hash,
            "layer_names": json.dumps(layer_names, separators=(",", ":")),
            "sample_lengths": json.dumps(
                self.probe_anchor.sample_lengths, separators=(",", ":")
            ),
            "sample_count": str(self.probe_anchor.sample_count),
            "answer_token_count": str(self.probe_anchor.answer_token_count),
            "anchor_loss": repr(self.anchor_loss),
            "anchor_accuracy": repr(self.anchor_accuracy),
        }
        return tensors, metadata

    def _compute_anchor_hash(self) -> str:
        tensors, metadata = self._anchor_tensors()
        digest = hashlib.sha256()
        for key, value in sorted(metadata.items()):
            digest.update(key.encode("utf-8"))
            digest.update(value.encode("utf-8"))
        for key, tensor in sorted(tensors.items()):
            value = tensor.detach().cpu().contiguous()
            digest.update(key.encode("utf-8"))
            digest.update(str(value.dtype).encode("ascii"))
            digest.update(json.dumps(list(value.shape)).encode("ascii"))
            digest.update(value.numpy().tobytes())
        return digest.hexdigest()

    def save_anchor(self, path: Path) -> None:
        try:
            from safetensors.torch import save_file
        except ImportError as exc:
            raise RuntimeError("safetensors is required for mechanism anchors") from exc
        tensors, metadata = self._anchor_tensors()
        metadata["anchor_hash"] = self.anchor_hash
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        save_file(tensors, str(temporary), metadata=metadata)
        temporary.replace(path)

    def load_anchor(self, path: Path) -> None:
        try:
            from safetensors import safe_open
            from safetensors.torch import load_file
        except ImportError as exc:
            raise RuntimeError("safetensors is required for mechanism anchors") from exc
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            metadata = dict(handle.metadata() or {})
        if (
            metadata.get("method") != self.method
            or int(metadata.get("seed", -1)) != self.seed
        ):
            raise RuntimeError("mechanism anchor method or seed mismatch")
        if metadata.get("probe_manifest_hash") != self.probe_manifest.manifest_hash:
            raise RuntimeError("mechanism anchor probe manifest mismatch")
        tensors = load_file(str(path), device="cpu")
        layer_names = tuple(json.loads(metadata["layer_names"]))
        self.factor_anchors = {}
        self.old_bases = {}
        for index, name in enumerate(layer_names):
            values = tensors[f"layer_{index:03d}_meta"]
            self.factor_anchors[name] = LayerFactorAnchor(
                tensors[f"layer_{index:03d}_a"],
                tensors[f"layer_{index:03d}_b"],
                float(values[0].item()),
                int(values[1].item()),
            )
            self.old_bases[name] = tensors[f"layer_{index:03d}_basis"]
        lengths = tuple(
            tuple(int(value) for value in batch)
            for batch in json.loads(metadata["sample_lengths"])
        )
        probe_count = len(lengths)
        self.probe_anchor = ProbeLogitAnchor(
            logits=tuple(
                tensors[f"probe_{index:03d}_logits"] for index in range(probe_count)
            ),
            targets=tuple(
                tensors[f"probe_{index:03d}_targets"] for index in range(probe_count)
            ),
            sample_lengths=lengths,
            sample_count=int(metadata["sample_count"]),
            answer_token_count=int(metadata["answer_token_count"]),
        )
        self.anchor_loss = float(metadata["anchor_loss"])
        self.anchor_accuracy = float(metadata["anchor_accuracy"])
        self.anchor_hash = self._compute_anchor_hash()
        if self.anchor_hash != metadata.get("anchor_hash"):
            raise RuntimeError("mechanism anchor content hash mismatch")

    def on_task_started(self, context: Any) -> None:
        if context.task_index == self.trace_task_index:
            self._record(context)

    def on_optimizer_step(self, context: Any) -> None:
        if context.task_index != self.trace_task_index:
            return
        local_step = int(context.task_optimizer_step)
        if local_step % self.interval == 0 or local_step == context.planned_task_steps:
            self._record(context)

    def _record(self, context: Any) -> None:
        import torch

        local_step = int(context.task_optimizer_step)
        if local_step in self._recorded_steps:
            return
        # Historical features are complete after Task 1.  Strategies may attach
        # their collector again at Task 2 startup, but trace probes must run
        # without those hooks installed.
        if self.feature_collector is not None:
            self.feature_collector.remove_hooks()
        if (
            self.probe_anchor is None
            or self.anchor_loss is None
            or self.anchor_accuracy is None
        ):
            raise RuntimeError("Task-2 trace cannot run without a Task-1 anchor")
        handles = list(iter_peft_lora_handles(self.model))
        traces = []
        for handle in handles:
            if (
                handle.name not in self.factor_anchors
                or handle.name not in self.old_bases
            ):
                raise RuntimeError(f"missing mechanism anchor for {handle.name}")
            trace = measure_layer_trace(
                handle.name,
                handle.a,
                handle.b,
                float(handle.layer.scaling[handle.adapter_name]),
                self.factor_anchors[handle.name],
                self.old_bases[handle.name],
            )
            traces.append(trace)
            self.layers.record(
                method=self.method,
                seed=self.seed,
                stage=context.task_index + 1,
                task=context.task_name,
                local_step=local_step,
                sequence_step=int(context.sequence_optimizer_step),
                probe_manifest_hash=self.probe_manifest.manifest_hash,
                anchor_hash=self.anchor_hash,
                **trace.to_dict(),
            )
        aggregate = aggregate_layer_traces(traces)
        endpoint = local_step in {0, int(context.planned_task_steps)}
        if endpoint and self.free_generation_evaluator is not None:
            if self.feature_collector is None:
                free_score = self.free_generation_evaluator()
            else:
                with self.feature_collector.suspend_capture():
                    free_score = self.free_generation_evaluator()
        else:
            free_score = None
        probe = evaluate_probe(
            self.model,
            self.probe_batches,
            self.probe_anchor,
            device=self.device,
            option_token_paths=self.option_token_paths,
            free_generation_exact_match=free_score,
            feature_collector=self.feature_collector,
        )
        violations = (
            self.wrp_violations_getter()
            if self.wrp_violations_getter is not None
            else {}
        )
        self.steps.record(
            method=self.method,
            seed=self.seed,
            stage=context.task_index + 1,
            task=context.task_name,
            local_step=local_step,
            sequence_step=int(context.sequence_optimizer_step),
            planned_task_steps=int(context.planned_task_steps),
            probe_manifest_hash=self.probe_manifest.manifest_hash,
            anchor_hash=self.anchor_hash,
            full_vocab_kl=probe.full_vocab_kl,
            task1_loss=probe.loss,
            task1_loss_delta=probe.loss - self.anchor_loss,
            task1_diagnostic_accuracy=probe.diagnostic_accuracy,
            task1_accuracy_delta=probe.diagnostic_accuracy - self.anchor_accuracy,
            invalid_count=probe.invalid_count,
            probe_samples=probe.sample_count,
            answer_tokens=probe.answer_token_count,
            free_generation_exact_match=probe.free_generation_exact_match,
            wrp_pre_violation=max(
                (float(value[0]) for value in violations.values()), default=0.0
            ),
            wrp_post_violation=max(
                (float(value[1]) for value in violations.values()), default=0.0
            ),
            allocated_memory=(
                int(torch.cuda.memory_allocated()) if torch.cuda.is_available() else 0
            ),
            reserved_memory=(
                int(torch.cuda.memory_reserved()) if torch.cuda.is_available() else 0
            ),
            **aggregate,
        )
        numeric = [
            probe.full_vocab_kl,
            probe.loss,
            probe.diagnostic_accuracy,
            *aggregate.values(),
        ]
        if not all(math.isfinite(float(value)) for value in numeric):
            raise FloatingPointError("mechanism trace contains NaN or Inf")
        self._recorded_steps.add(local_step)

    def write(self, root: Path) -> None:
        if not self.steps.rows or not self.layers.rows:
            raise RuntimeError("mechanism trace has no recorded Task-2 rows")
        planned_values = {int(row["planned_task_steps"]) for row in self.steps.rows}
        if len(planned_values) != 1:
            raise RuntimeError("mechanism trace has inconsistent planned steps")
        planned = planned_values.pop()
        expected = [0, *range(self.interval, planned + 1, self.interval)]
        if expected[-1] != planned:
            expected.append(planned)
        observed = [int(row["local_step"]) for row in self.steps.rows]
        if observed != expected:
            raise RuntimeError(
                f"mechanism trace step schedule differs: {observed} != {expected}"
            )
        root.mkdir(parents=True, exist_ok=True)
        self.steps.write(root / "task2_steps.parquet")
        self.layers.write(root / "layers.parquet")
        atomic_json(root / "probe_manifest.json", self.probe_manifest.to_dict())
