import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

from sfor_cl.config.presets import compose_paper_config
from sfor_cl.config.schema import MethodConfig
from sfor_cl.evaluation.sequence import sequence_summary
from sfor_cl.methods.registry import create_method
from sfor_cl.models.factory import adaptation_mode
from sfor_cl.runtime import revision_experiments
from sfor_cl.runtime.manifest import stable_run_id
from sfor_cl.runtime.planner import run_planner
from sfor_cl.runtime.revision_experiments import expand_revision_recipe
from sfor_cl.training.runner import (
    _TokenizedRows,
    batched_rows,
    is_reference_method,
    replay_sequence_step_count,
    requires_feature_collector,
    should_record_probe,
)

ROOT = Path(__file__).parents[2]


class RevisionProtocolTest(unittest.TestCase):
    def test_tokenization_reserves_target_tokens_when_prompt_is_truncated(self) -> None:
        class Tokenizer:
            eos_token = "<eos>"

            @staticmethod
            def __call__(
                text: str, *, add_special_tokens: bool
            ) -> dict[str, list[int]]:
                if add_special_tokens:
                    return {"input_ids": [0, 1, 2, 3, 4, 5]}
                return {"input_ids": [8, 9]}

        rows = [{"text": "long input", "label": 1}]
        tokenized = _TokenizedRows(rows, "ag_news", Tokenizer(), max_length=5)[0]

        self.assertEqual(tokenized["input_ids"], [3, 4, 5, 8, 9])
        self.assertEqual(tokenized["labels"], [-100, -100, -100, 8, 9])
        self.assertTrue(any(label != -100 for label in tokenized["labels"]))

    def test_manifest_contains_qwen3_dense_family(self) -> None:
        manifest = json.loads((ROOT / "model" / "manifest.yaml").read_text())
        expected = {
            "qwen3_0_6b_base",
            "qwen3_1_7b_base",
            "qwen3_4b_base",
            "qwen3_8b_base",
            "qwen3_14b_base",
            "qwen3_32b_base",
        }
        self.assertTrue(expected.issubset(manifest["models"]))
        self.assertTrue(
            all(
                manifest["models"][alias]["repository"].startswith("Qwen/Qwen3-")
                for alias in expected
            )
        )

    def test_revision_baselines_are_registered(self) -> None:
        for name in (
            "seq_lora",
            "inc_lora",
            "replay",
            "replay_5pct",
            "lwf",
            "per_task_ft",
            "mtl",
            "per_task_lora",
            "mtl_lora",
            "projected_lora",
            "adaptive_svd_ft",
            "n_lora",
        ):
            with self.subTest(name=name):
                self.assertIsNotNone(create_method(name))

    def test_revision_baselines_have_composable_configs(self) -> None:
        expected = {
            "seq_lora.yaml",
            "inc_lora.yaml",
            "replay.yaml",
            "replay_5pct.yaml",
            "lwf.yaml",
            "per_task_ft.yaml",
            "mtl.yaml",
            "per_task_lora.yaml",
            "mtl_lora.yaml",
            "projected_lora.yaml",
            "adaptive_svd_ft.yaml",
        }
        self.assertTrue(
            expected.issubset(
                {path.name for path in (ROOT / "configs" / "method").glob("*.yaml")}
            )
        )

    def test_baseline_specific_config_reaches_strategy(self) -> None:
        replay = create_method(
            "replay", MethodConfig(name="replay", replay_capacity=17)
        )
        lwf = create_method(
            "lwf", MethodConfig(name="lwf", lwf_temperature=3.0, lwf_weight=0.25)
        )
        ewc = create_method(
            "ewc", MethodConfig(name="ewc", ewc_lambda=17.0, fisher_samples=9)
        )
        self.assertEqual(replay.memory.capacity, 17)
        self.assertEqual(lwf.temperature, 3.0)
        self.assertEqual(lwf.weight, 0.25)
        self.assertEqual(ewc.weight, 17.0)

    def test_replay_uses_the_experiment_seed(self) -> None:
        replay = create_method(
            "replay",
            MethodConfig(name="replay", replay_capacity=17),
            seed=2026,
        )
        self.assertEqual(replay.memory.seed, 2026)

    def test_inc_lora_expands_without_orthogonality_penalty(self) -> None:
        method = create_method("inc_lora")
        self.assertEqual(method.weight, 0.0)
        self.assertFalse(method.bounded_growth)

    def test_n_lora_penalizes_first_task_effective_update(self) -> None:
        from types import SimpleNamespace

        import torch
        from torch import nn

        layer = SimpleNamespace(
            lora_A={"default": nn.Linear(2, 1, bias=False)},
            lora_B={"default": nn.Linear(1, 2, bias=False)},
            scaling={"default": 1.0},
        )
        with torch.no_grad():
            layer.lora_A["default"].weight.copy_(torch.tensor([[1.0, 2.0]]))
            layer.lora_B["default"].weight.copy_(torch.tensor([[3.0], [4.0]]))

        class Model:
            @staticmethod
            def named_modules() -> list[tuple[str, object]]:
                return [("block.q_proj", layer)]

        method = create_method(
            "n_lora", MethodConfig(name="n_lora", n_lora_l1_weight=0.1)
        )
        from sfor_cl.models.task_blocks import BlockSpan

        method.block_manager.spans["block.q_proj"] = [BlockSpan(0, 1, 0)]
        augmented = method.augment_loss(
            torch.tensor(0.0), SimpleNamespace(task_index=0, model=Model())
        )
        self.assertAlmostEqual(float(augmented.item()), 2.1, places=5)

    def test_replay_reservoir_is_bounded_and_deterministic(self) -> None:
        from sfor_cl.methods.replay import ReplayMemory

        first = ReplayMemory(capacity=3, seed=42)
        second = ReplayMemory(capacity=3, seed=42)
        for value in range(10):
            first.add("task", {"id": value})
            second.add("task", {"id": value})
        self.assertEqual(first.rows, second.rows)
        self.assertEqual(len(first.rows), 3)

    def test_replay_strategy_collects_candidates_after_each_task(self) -> None:
        from types import SimpleNamespace

        method = create_method("replay", MethodConfig(name="replay", replay_capacity=2))
        context = SimpleNamespace(
            task_name="task_a",
            method_data={
                "replay_candidates": lambda task: [
                    {"task": task, "id": 1},
                    {"task": task, "id": 2},
                    {"task": task, "id": 3},
                ]
            },
        )
        method.after_task(context)
        self.assertEqual(len(method.memory.rows), 2)
        self.assertTrue(all(row.task_name == "task_a" for row in method.memory.rows))
        self.assertTrue(
            all(row.tokenized["task"] == "task_a" for row in method.memory.rows)
        )

    def test_replay_preserves_the_common_optimizer_step_budget(self) -> None:
        self.assertEqual(
            replay_sequence_step_count(
                current_batch_counts=(2000, 2000),
                task_example_counts=(2000, 2000),
                replay_capacity=500,
                micro_batch_size=1,
                epochs=1,
                accumulation=8,
            ),
            500,
        )

    def test_lwf_distillation_is_zero_for_identical_logits(self) -> None:
        from sfor_cl.methods.lwf import distillation_kl

        logits = np.array([[1.0, 2.0, -1.0]], dtype=np.float64)
        self.assertAlmostEqual(distillation_kl(logits, logits, temperature=2.0), 0.0)

    def test_reference_methods_declare_execution_mode(self) -> None:
        self.assertEqual(create_method("per_task_ft").execution_mode, "per_task")
        self.assertEqual(create_method("mtl").execution_mode, "joint")
        self.assertEqual(create_method("per_task_lora").adaptation, "lora")
        self.assertEqual(create_method("mtl_lora").adaptation, "lora")

    def test_model_factory_distinguishes_full_tuning_from_lora(self) -> None:
        self.assertEqual(adaptation_mode("seqft"), "full")
        self.assertEqual(adaptation_mode("per_task_ft"), "full")
        self.assertEqual(adaptation_mode("seq_lora"), "lora")
        self.assertEqual(adaptation_mode("sfor"), "lora")

    def test_qwen3_presets_keep_quantization_protocol_explicit(self) -> None:
        self.assertEqual(
            compose_paper_config(["model=qwen3_4b_base"]).model.quantization,
            "none",
        )

    def test_standard_cl_4_matches_published_orders(self) -> None:
        expected = {
            "order_1": (
                "dbpedia_14",
                "amazon_polarity",
                "yahoo_answers_topics",
                "ag_news",
            ),
            "order_2": (
                "dbpedia_14",
                "amazon_polarity",
                "ag_news",
                "yahoo_answers_topics",
            ),
            "order_3": (
                "yahoo_answers_topics",
                "amazon_polarity",
                "ag_news",
                "dbpedia_14",
            ),
        }
        for order, task_names in expected.items():
            with self.subTest(order=order):
                config = compose_paper_config(
                    ["benchmark=standard_cl_4", f"benchmark.order={order}"]
                )
                self.assertEqual(
                    tuple(task.name for task in config.benchmark.tasks), task_names
                )

    def test_revision_variants_change_algorithm_and_probe_settings(self) -> None:
        gradient_only = compose_paper_config(
            [
                "model=qwen3_4b_base",
                "method=sfor",
                "experiment.variant=freeze_b_gradient_projection",
            ]
        )
        self.assertTrue(gradient_only.method.freeze_b)
        self.assertTrue(gradient_only.method.gradient_projection)
        self.assertFalse(gradient_only.method.wrp)

        gauge = compose_paper_config(
            [
                "model=qwen3_4b_base",
                "method=sfor",
                "experiment.variant=gauge_normalized",
            ]
        )
        self.assertTrue(gauge.probe.gauge_normalization)

        from sfor_cl.config.validate import ConfigError

        with self.assertRaisesRegex(ConfigError, "Fisher quadratic"):
            compose_paper_config(
                [
                    "model=qwen3_4b_base",
                    "method=sfor",
                    "experiment.variant=fisher_probe",
                ]
            )
        self.assertEqual(
            compose_paper_config(["model=qwen3_32b_base"]).model.quantization,
            "4bit",
        )

    def test_evaluation_rows_are_batched_without_dropping_tail(self) -> None:
        self.assertEqual(
            list(batched_rows(range(5), 2)),
            [(0, 1), (2, 3), (4,)],
        )

    def test_probe_interval_uses_completed_optimizer_steps(self) -> None:
        self.assertFalse(should_record_probe(49, 50))
        self.assertTrue(should_record_probe(50, 50))
        self.assertFalse(should_record_probe(51, 50))

    def test_revision_main_grid_uses_qwen3_and_all_seeds(self) -> None:
        cells = expand_revision_recipe("main")
        self.assertTrue(cells)
        self.assertTrue(all(cell.model.startswith("qwen3_") for cell in cells))
        self.assertEqual({cell.seed for cell in cells}, {42, 2026, 38})
        self.assertIn("ewc", {cell.method for cell in cells})
        self.assertIn("n_lora", {cell.method for cell in cells})
        self.assertEqual(
            {cell.benchmark for cell in cells}, {"official_cl_benchmark_v3"}
        )
        self.assertEqual(
            {cell.order for cell in cells}, {"order_1", "order_2", "order_3"}
        )
        self.assertEqual(len(cells), 270)
        self.assertNotIn("cl_lora", {cell.method for cell in cells})
        counts = {
            method: sum(cell.method == method for cell in cells)
            for method in {cell.method for cell in cells}
        }
        self.assertEqual(counts["inc_lora"], 18)
        self.assertEqual(counts["mature_sfor"], 18)

    def test_second_backbone_v2_is_the_frozen_unquantized_official_contract(
        self,
    ) -> None:
        from sfor_cl.runtime.revision_experiments import expand_revision_recipe

        cells = expand_revision_recipe("second_backbone_order1_v2")
        self.assertEqual(len(cells), 15)
        self.assertEqual({cell.model for cell in cells}, {"mistral_7b_base"})
        self.assertEqual(
            {cell.benchmark for cell in cells}, {"official_cl_benchmark_v3"}
        )
        self.assertEqual({cell.order for cell in cells}, {"order_1"})
        self.assertEqual({cell.seed for cell in cells}, {38, 42, 2026})
        for cell in cells:
            self.assertIn("model.quantization=none", cell.overrides)
            self.assertNotIn("/diskd/", cell.command())
            self.assertNotIn("/root/" + "autodl-tmp", cell.command())
            config = compose_paper_config(cell.command().split()[4:])
            self.assertEqual(config.model.quantization, "none")
            self.assertEqual(config.trainer.precision, "bf16")
            self.assertEqual(config.benchmark.prompt_template, "olora_literal_v1")
            self.assertEqual(config.evaluation.decoding, "free_greedy")
            self.assertEqual(config.experiment.stage_evaluation, True)
            self.assertEqual(cell.namespace, "revision")
            self.assertEqual(cell.variant, "mistral_unquantized_official_order1_v2")
            self.assertEqual(
                cell.artifacts, ("mistral_unquantized_official_order1_v2",)
            )
            self.assertEqual(
                [task.name for task in config.benchmark.tasks],
                ["dbpedia", "amazon", "yahoo", "agnews"],
            )

    def test_clean_olora_bsr_extension_is_one_seed_six_cell_cohort(self) -> None:
        cells = expand_revision_recipe("olora_bsr_clean_v1")
        self.assertEqual(len(cells), 6)
        self.assertEqual(
            {cell.model for cell in cells}, {"qwen3_4b_base", "qwen3_8b_base"}
        )
        self.assertEqual({cell.method for cell in cells}, {"olora_bsr_clean"})
        self.assertEqual(
            {cell.order for cell in cells}, {"order_1", "order_2", "order_3"}
        )
        self.assertEqual({cell.seed for cell in cells}, {42})
        self.assertEqual(
            {cell.benchmark for cell in cells}, {"official_cl_benchmark_v3"}
        )
        self.assertEqual({cell.variant for cell in cells}, {"olora_bsr_clean_v1"})
        self.assertEqual(len(expand_revision_recipe("main")), 270)

    def test_olora_component_recipes_are_isolated_twelve_cell_cohorts(self) -> None:
        trace = expand_revision_recipe("olora_component_trace_v1")
        ablation = expand_revision_recipe("olora_component_ablation_v1")
        self.assertEqual(len(trace), 6)
        self.assertEqual(len(ablation), 6)
        self.assertEqual(
            {cell.method for cell in trace},
            {"olora_hard_only", "olora_effective_only"},
        )
        self.assertEqual(
            {cell.method for cell in ablation},
            {"olora_hard_only", "olora_effective_only"},
        )
        self.assertTrue(all(cell.namespace == "revision" for cell in trace + ablation))
        self.assertEqual(len(expand_revision_recipe("main")), 270)

    def test_olora_component_family_completion_is_isolated_six_cell_cohort(
        self,
    ) -> None:
        cells = expand_revision_recipe("olora_component_family_trace_completion_v1")

        self.assertEqual(len(cells), 6)
        self.assertEqual({cell.method for cell in cells}, {"olora", "bod_olora"})
        self.assertEqual({cell.model for cell in cells}, {"qwen3_8b_base"})
        self.assertEqual(
            {cell.benchmark for cell in cells}, {"official_cl_benchmark_v3"}
        )
        self.assertEqual({cell.order for cell in cells}, {"order_1"})
        self.assertEqual({cell.seed for cell in cells}, {42, 2026, 38})
        self.assertEqual({cell.variant for cell in cells}, {"olora_component_trace_v1"})
        self.assertTrue(
            all("experiment.max_tasks=2" in cell.overrides for cell in cells)
        )
        self.assertTrue(all("method.alpha=32" in cell.overrides for cell in cells))
        self.assertTrue(all("method.dropout=0.1" in cell.overrides for cell in cells))
        self.assertEqual(len({cell.cell_id for cell in cells}), 6)
        self.assertEqual(len(expand_revision_recipe("main")), 270)

    def test_olora_component_ablation_completion_is_isolated_six_cell_cohort(
        self,
    ) -> None:
        cells = expand_revision_recipe("olora_component_ablation_completion_v1")

        self.assertEqual(len(cells), 6)
        self.assertEqual({cell.method for cell in cells}, {"olora", "bod_olora"})
        self.assertEqual({cell.model for cell in cells}, {"qwen3_8b_base"})
        self.assertEqual(
            {cell.benchmark for cell in cells}, {"official_cl_benchmark_v3"}
        )
        self.assertEqual({cell.order for cell in cells}, {"order_1"})
        self.assertEqual({cell.seed for cell in cells}, {42, 2026, 38})
        self.assertEqual(
            {cell.variant for cell in cells}, {"olora_component_ablation_v1"}
        )
        self.assertTrue(
            all("experiment.max_tasks=2" not in cell.overrides for cell in cells)
        )
        self.assertTrue(all("method.alpha=32" in cell.overrides for cell in cells))
        self.assertTrue(all("method.dropout=0.1" in cell.overrides for cell in cells))
        self.assertEqual(len({cell.cell_id for cell in cells}), 6)
        self.assertEqual(len(expand_revision_recipe("main")), 270)

    def test_olora_hard_protection_recipe_is_exactly_the_requested_twelve_cells(
        self,
    ) -> None:
        cells = expand_revision_recipe("olora_hard_protection_v1")

        self.assertEqual(len(cells), 12)
        self.assertEqual(len({cell.cell_id for cell in cells}), 12)
        self.assertEqual({cell.model for cell in cells}, {"qwen3_8b_base"})
        self.assertEqual(
            {cell.benchmark for cell in cells}, {"official_cl_benchmark_v3"}
        )
        self.assertEqual({cell.seed for cell in cells}, {42, 2026, 38})
        main = [
            cell
            for cell in cells
            if cell.variant == "hard_protection_main_completion_v1"
        ]
        nested = [
            cell
            for cell in cells
            if cell.variant == "hard_protection_nested_ablation_v1"
        ]
        self.assertEqual(len(main), 6)
        self.assertEqual({cell.method for cell in main}, {"olora_hard_only"})
        self.assertEqual({cell.order for cell in main}, {"order_2", "order_3"})
        self.assertEqual(len(nested), 6)
        self.assertEqual(
            {cell.method for cell in nested},
            {"olora_retraction_only", "olora_retraction_projection"},
        )
        self.assertEqual({cell.order for cell in nested}, {"order_1"})
        for cell in cells:
            config = compose_paper_config(cell.command().split()[4:])
            self.assertFalse(config.experiment.stage_evaluation)
            self.assertIsNone(config.experiment.train_sample_cap)
            self.assertFalse(config.probe.enabled)
            self.assertEqual(config.method.rank, 8)
            self.assertEqual(config.method.alpha, 32)
            self.assertEqual(config.method.dropout, 0.1)
            self.assertEqual(config.method.target_modules, ("q_proj", "v_proj"))
            self.assertEqual(config.trainer.precision, "bf16")
            self.assertEqual(config.trainer.scheduler, "constant")

    def test_qwen3_mmlu_hard_training_is_exactly_three_deferred_order1_cells(
        self,
    ) -> None:
        cells = expand_revision_recipe("qwen3_mmlu_hard_training_v1")

        self.assertEqual(len(cells), 3)
        self.assertEqual(len({cell.cell_id for cell in cells}), 3)
        self.assertEqual({cell.model for cell in cells}, {"qwen3_8b_base"})
        self.assertEqual(
            {cell.benchmark for cell in cells}, {"official_cl_benchmark_v3"}
        )
        self.assertEqual({cell.method for cell in cells}, {"olora_hard_only"})
        self.assertEqual({cell.order for cell in cells}, {"order_1"})
        self.assertEqual({cell.seed for cell in cells}, {42, 2026, 38})
        self.assertEqual(
            {cell.variant for cell in cells}, {"qwen3_mmlu_hard_training_v1"}
        )
        for cell in cells:
            self.assertNotIn("/root/" + "autodl-tmp", cell.command())
            self.assertNotIn("/diskd/", cell.command())
            config = compose_paper_config(cell.command().split()[4:])
            self.assertFalse(config.experiment.stage_evaluation)
            self.assertFalse(config.probe.enabled)
            self.assertEqual(config.method.bsr_effective_weight, 0.0)
            self.assertEqual(config.method.rank, 8)
            self.assertEqual(config.method.alpha, 32)
            self.assertEqual(config.method.dropout, 0.1)
            self.assertEqual(config.method.target_modules, ("q_proj", "v_proj"))
            self.assertEqual(config.trainer.precision, "bf16")
            self.assertEqual(config.trainer.scheduler, "constant")
        self.assertEqual(len(expand_revision_recipe("main")), 270)

    def test_olora_hard_protection_bridge_is_small_and_exercises_task_two(self) -> None:
        cells = expand_revision_recipe("olora_hard_protection_bridge_v1")

        self.assertEqual(len(cells), 1)
        config = compose_paper_config(cells[0].command().split()[4:])
        self.assertEqual(config.method.name, "olora_hard_only")
        self.assertEqual(config.benchmark.order, "order_2")
        self.assertEqual(config.seed, 42)
        self.assertEqual(config.experiment.max_tasks, 2)
        self.assertEqual(config.experiment.train_sample_cap, 64)
        self.assertEqual(config.experiment.test_sample_cap, 32)
        self.assertFalse(config.experiment.stage_evaluation)

    def test_faithful_main_grid_auditor_reports_the_complete_axes(self) -> None:
        audit = getattr(revision_experiments, "audit_faithful_main_grid", None)
        self.assertIsNotNone(audit)

        report = audit(expand_revision_recipe("main"))

        self.assertEqual(report["cell_count"], 270)
        self.assertEqual(report["cells_per_method"], 18)
        self.assertEqual(report["benchmark"], "official_cl_benchmark_v3")
        self.assertEqual(report["models"], ("qwen3_4b_base", "qwen3_8b_base"))
        self.assertEqual(report["orders"], ("order_1", "order_2", "order_3"))
        self.assertEqual(report["seeds"], (42, 2026, 38))

    def test_revision_yaml_mirrors_match_the_executable_v3_axes(self) -> None:
        main = yaml.safe_load(
            (ROOT / "configs/experiment/revision/main.yaml").read_text(encoding="utf-8")
        )
        validation = yaml.safe_load(
            (ROOT / "configs/experiment/revision/baseline_validation.yaml").read_text(
                encoding="utf-8"
            )
        )
        cells = expand_revision_recipe("main")

        self.assertEqual(main["benchmarks"], ["official_cl_benchmark_v3"])
        self.assertEqual(validation["benchmarks"], ["official_cl_benchmark_v3"])
        self.assertEqual(main["models"], ["qwen3_4b_base", "qwen3_8b_base"])
        self.assertEqual(main["orders"], ["order_1", "order_2", "order_3"])
        self.assertEqual(main["seeds"], [42, 2026, 38])
        self.assertEqual(main["methods"], list(dict.fromkeys(c.method for c in cells)))
        self.assertEqual(len(main["methods"]), 15)
        self.assertNotIn("cl_lora", main["methods"])

    def test_every_main_cell_resolves_the_faithful_v3_protocol(self) -> None:
        for cell in expand_revision_recipe("main"):
            with self.subTest(cell=cell.cell_id):
                config = compose_paper_config(cell.command().split()[4:])
                self.assertEqual(config.benchmark.name, "official_cl_benchmark_v3")
                self.assertEqual(config.benchmark.prompt_template, "olora_literal_v1")
                self.assertEqual(
                    {task.name: task.train_samples for task in config.benchmark.tasks},
                    {
                        "dbpedia": 10_000,
                        "amazon": 5_000,
                        "yahoo": 10_000,
                        "agnews": 4_000,
                    },
                )
                self.assertEqual(
                    {task.test_samples for task in config.benchmark.tasks}, {7_600}
                )
                self.assertEqual(config.method.rank, 8)
                self.assertEqual(config.method.alpha, 32)
                self.assertEqual(config.method.dropout, 0.1)
                self.assertEqual(config.method.target_modules, ("q_proj", "v_proj"))
                self.assertEqual(config.trainer.epochs, 1)
                self.assertEqual(config.trainer.micro_batch_size, 1)
                self.assertEqual(config.trainer.gradient_accumulation_steps, 8)
                self.assertEqual(config.trainer.learning_rate, 1e-4)
                self.assertEqual(config.trainer.weight_decay, 0.0)
                self.assertEqual(config.trainer.scheduler, "constant")
                self.assertEqual(config.trainer.max_input_length, 512)
                self.assertEqual(config.evaluation.batch_size, 4)
                self.assertEqual(config.evaluation.max_new_tokens, 50)
                self.assertEqual(config.evaluation.decoding, "free_greedy")
                self.assertFalse(config.probe.enabled)

    def test_fixed_total_rank_matches_four_task_capacity(self) -> None:
        cells = expand_revision_recipe("fixed_total_rank")
        task_block = {
            "inc_lora",
            "olora",
            "n_lora",
            "sd_lora",
            "inflora",
            "olora_bsr",
            "sd_lora_bsr",
        }
        self.assertEqual(
            {cell.rank for cell in cells if cell.method in task_block}, {2}
        )
        self.assertEqual(
            {cell.rank for cell in cells if cell.method not in task_block}, {8}
        )
        self.assertTrue(
            all(cell.rank * 4 == 8 for cell in cells if cell.method in task_block)
        )
        self.assertTrue(
            all(
                "method.alpha=4" in cell.overrides
                for cell in cells
                if cell.method in task_block
            )
        )
        self.assertTrue(
            all(
                "method.max_rank=8" in cell.overrides
                for cell in cells
                if cell.method == "mature_sfor"
            )
        )
        self.assertEqual(
            {cell.benchmark for cell in cells}, {"official_cl_benchmark_v3"}
        )
        task_block_cell = next(cell for cell in cells if cell.method == "inflora")
        config = compose_paper_config(task_block_cell.command().split()[4:])
        self.assertEqual(config.benchmark.name, "official_cl_benchmark_v3")
        self.assertEqual(config.method.rank, 2)
        self.assertEqual(config.method.alpha, 4)
        self.assertEqual(config.method.dropout, 0.1)
        self.assertEqual(config.trainer.scheduler, "constant")
        self.assertEqual(config.evaluation.decoding, "free_greedy")

    def test_baseline_validation_has_four_train_holdout_candidates_per_method(
        self,
    ) -> None:
        cells = expand_revision_recipe("baseline_validation")
        self.assertEqual(len(cells), 36)
        self.assertNotIn("cl_lora", {cell.method for cell in cells})
        self.assertEqual({cell.variant for cell in cells}, {"validation_only"})
        counts = {
            method: sum(cell.method == method for cell in cells)
            for method in {cell.method for cell in cells}
        }
        self.assertEqual(set(counts.values()), {4})
        self.assertTrue(all(cell.overrides for cell in cells))

    def test_main_outcomes_disable_probes_but_mechanism_keeps_them(self) -> None:
        main_cells = expand_revision_recipe("main")
        self.assertEqual({cell.variant for cell in main_cells}, {"main_outcomes"})
        main = compose_paper_config(
            [
                "experiment=revision/main",
                "model=qwen3_4b_base",
                "benchmark=official_cl_benchmark_v3",
                "method=seq_lora",
                "experiment.variant=main_outcomes",
            ]
        )
        mechanism = compose_paper_config(
            [
                "experiment=revision/mechanism",
                "model=qwen3_4b_base",
                "benchmark=trace",
                "method=sfor",
                "experiment.variant=mechanism_probe",
            ]
        )
        self.assertFalse(main.probe.enabled)
        self.assertTrue(mechanism.probe.enabled)

    def test_mechanism_grid_uses_one_high_frequency_probe_variant(self) -> None:
        cells = expand_revision_recipe("mechanism")
        self.assertEqual({cell.variant for cell in cells}, {"mechanism_probe"})
        config = compose_paper_config(
            [
                "model=qwen3_4b_base",
                "method=sfor",
                "experiment.variant=mechanism_probe",
            ]
        )
        self.assertEqual(config.probe.every_optimizer_steps, 10)

    def test_stability_plasticity_is_a_postprocessing_only_recipe(self) -> None:
        self.assertEqual(expand_revision_recipe("stability_plasticity"), ())

    def test_every_revision_cell_composes_to_a_valid_config(self) -> None:
        for cell in expand_revision_recipe("all"):
            overrides = [
                f"experiment=revision/{cell.recipe}",
                f"model={cell.model}",
                f"benchmark={cell.benchmark}",
                f"method={cell.method}",
                f"trainer.epochs={cell.epochs}",
                f"method.rank={cell.rank}",
                f"benchmark.order={cell.order}",
                f"experiment.variant={cell.variant}",
                f"seed={cell.seed}",
                *cell.overrides,
            ]
            with self.subTest(cell=cell.cell_id):
                compose_paper_config(overrides)

    def test_scaling_grid_uses_one_dense_model_family(self) -> None:
        cells = expand_revision_recipe("scaling")
        self.assertEqual(
            {cell.model for cell in cells},
            {
                "qwen3_0_6b_base",
                "qwen3_1_7b_base",
                "qwen3_4b_base",
                "qwen3_8b_base",
                "qwen3_14b_base",
            },
        )
        expected_ranks = {
            "qwen3_0_6b_base": 4,
            "qwen3_1_7b_base": 6,
            "qwen3_4b_base": 8,
            "qwen3_8b_base": 13,
            "qwen3_14b_base": 16,
        }
        self.assertEqual(
            {
                model: {cell.rank for cell in cells if cell.model == model}
                for model in expected_ranks
            },
            {model: {rank} for model, rank in expected_ranks.items()},
        )

    def test_full_tuning_references_are_limited_to_qwen3_4b(self) -> None:
        cells = expand_revision_recipe("full_references")
        self.assertEqual({cell.model for cell in cells}, {"qwen3_4b_base"})
        self.assertEqual({cell.method for cell in cells}, {"per_task_ft", "mtl"})

    def test_sculpting_group_has_an_unconstrained_full_tuning_control(self) -> None:
        cells = expand_revision_recipe("sculpting_baseline")
        self.assertEqual({cell.method for cell in cells}, {"seqft", "adaptive_svd_ft"})

    def test_reference_methods_route_to_reference_runner(self) -> None:
        for name in ("per_task_ft", "mtl", "per_task_lora", "mtl_lora"):
            self.assertTrue(is_reference_method(name))
        self.assertFalse(is_reference_method("seq_lora"))

    def test_projected_lora_uses_the_historical_feature_collector(self) -> None:
        self.assertTrue(requires_feature_collector("base_svd"))
        self.assertTrue(requires_feature_collector("projected_lora"))

    def test_reference_scores_are_written_for_intransigence(self) -> None:
        from sfor_cl.evaluation.evaluator import write_reference_scores

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "single_task_scores.csv"
            write_reference_scores(
                path,
                ("task_a", "task_b"),
                np.array([0.8, 0.9]),
                reference_type="single_task_lora",
            )
            payload = json.loads(path.with_suffix(".json").read_text())
        self.assertEqual(payload["reference_type"], "single_task_lora")
        self.assertAlmostEqual(payload["mean"], 0.85)

    def test_main_has_matched_standard_cl_single_task_references(self) -> None:
        main_cells = expand_revision_recipe("main")
        reference_cells = expand_revision_recipe("references")
        required = {(cell.model, cell.benchmark, cell.seed) for cell in main_cells}
        available = {
            (cell.model, cell.benchmark, cell.seed)
            for cell in reference_cells
            if cell.method == "per_task_lora"
        }

        self.assertTrue(required.issubset(available))

    def test_run_id_uses_nested_experiment_name(self) -> None:
        run_id = stable_run_id({"experiment": {"name": "revision/main"}, "seed": 42})
        self.assertTrue(run_id.startswith("revision-main-s42-"))
        self.assertNotIn(":", run_id)

    def test_planner_accepts_revision_namespace(self) -> None:
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            status = run_planner(["experiment=revision/pilot"], True, False)
        payload = json.loads(output.getvalue())
        self.assertEqual(status, 0)
        self.assertEqual(payload["cell_count"], 3)
        self.assertTrue(
            all(
                "experiment=revision/pilot" in cell["command"]
                for cell in payload["cells"]
            )
        )

    def test_sequence_summary_exposes_immediate_acquisition_and_intransigence(
        self,
    ) -> None:
        scores = np.array(
            [[0.8, np.nan], [0.7, 0.9]],
            dtype=np.float64,
        )
        summary = sequence_summary(scores, single_task_scores=np.array([0.85, 0.95]))
        self.assertAlmostEqual(summary.immediate_acquisition, 0.85)
        self.assertAlmostEqual(summary.intransigence, 0.05)
        self.assertAlmostEqual(summary.aa, 0.8)

    def test_probe_update_metrics_include_real_update_observables(self) -> None:
        from sfor_cl.probes.recorder import update_observables

        result = update_observables(
            a=np.eye(2),
            b=np.eye(2),
            previous_a=np.zeros((2, 2)),
            inputs=np.ones((2, 2)),
        )
        self.assertEqual(
            set(result),
            {
                "a_norm",
                "b_norm",
                "ba_norm",
                "delta_ba_norm",
                "output_perturbation_norm",
            },
        )
        self.assertGreater(result["ba_norm"], 0.0)

    def test_gauge_normalization_preserves_real_lora_update(self) -> None:
        from sfor_cl.probes.mechanism import gauge_normalize

        a = np.array([[4.0, 0.0], [0.0, 4.0]])
        b = np.array([[0.25, 0.0], [0.0, 0.25]])
        normalized_a, normalized_b = gauge_normalize(a, b)
        np.testing.assert_allclose(normalized_b @ normalized_a, b @ a)
        self.assertAlmostEqual(
            np.linalg.norm(normalized_a), np.linalg.norm(normalized_b)
        )

    def test_old_task_harm_probes_have_known_values(self) -> None:
        from sfor_cl.probes.mechanism import (
            diagonal_fisher_quadratic,
            logits_kl,
            projection_energy_ratio,
        )

        logits = np.array([[1.0, 2.0]])
        self.assertAlmostEqual(logits_kl(logits, logits), 0.0)
        update = np.array([[3.0, 4.0]])
        basis = np.array([[1.0], [0.0]])
        self.assertAlmostEqual(projection_energy_ratio(update, basis), 9.0 / 25.0)
        self.assertAlmostEqual(
            diagonal_fisher_quadratic(np.array([1.0, 2.0]), np.array([2.0, 3.0])),
            14.0,
        )

    def test_low_rank_norms_match_materialized_updates(self) -> None:
        from sfor_cl.probes.mechanism import (
            low_rank_delta_norm,
            low_rank_map_norm,
        )

        a = np.array([[1.0, 2.0], [0.0, 1.0]])
        b = np.array([[2.0, 0.0], [1.0, 3.0]])
        old_a = a * 0.5
        old_b = b * 0.75
        self.assertAlmostEqual(low_rank_map_norm(a, b), np.linalg.norm(b @ a))
        self.assertAlmostEqual(
            low_rank_delta_norm(a, b, old_a, old_b),
            np.linalg.norm(b @ a - old_b @ old_a),
        )

    def test_low_rank_norms_include_effective_lora_scaling(self) -> None:
        from sfor_cl.probes.mechanism import (
            low_rank_delta_norm,
            low_rank_map_norm,
        )

        a = np.eye(2)
        b = np.eye(2)
        old_a = np.eye(2)
        old_b = np.eye(2)
        self.assertAlmostEqual(
            low_rank_map_norm(a, b, scaling=2.0), np.linalg.norm(2.0 * b @ a)
        )
        self.assertAlmostEqual(
            low_rank_delta_norm(
                a,
                b,
                old_a,
                old_b,
                scaling=2.0,
                previous_scaling=1.0,
            ),
            np.linalg.norm(2.0 * b @ a - old_b @ old_a),
        )

    def test_adaptive_svd_rank_and_projection_follow_sculpting_equations(self) -> None:
        from sfor_cl.methods.adaptive_svd_ft import (
            adaptive_retained_rank,
            project_matrix_gradient,
        )

        self.assertEqual(adaptive_retained_rank(100, 1.0, 0.1, 0.8), 80)
        self.assertEqual(adaptive_retained_rank(100, 0.5, 0.1, 0.8), 45)
        self.assertEqual(adaptive_retained_rank(100, 2.0, 0.1, 0.8), 80)

        gradient = np.array([[1.0, 2.0], [3.0, 4.0]])
        u_high = np.array([[1.0], [0.0]])
        v_high = np.array([[1.0], [0.0]])
        projected = project_matrix_gradient(gradient, u_high, v_high)
        np.testing.assert_allclose(projected, np.array([[0.0, 2.0], [3.0, 4.0]]))

    def test_adaptive_svd_leaves_the_first_task_unconstrained(self) -> None:
        from types import SimpleNamespace

        from sfor_cl.methods.adaptive_svd_ft import AdaptiveSvdFtStrategy

        class Collector:
            def __init__(self) -> None:
                self.attached = []

            def remove(self) -> None:
                pass

            def attach(self, modules) -> None:
                self.attached = list(modules)

        module = SimpleNamespace(weight=SimpleNamespace(ndim=2))
        model = SimpleNamespace(
            named_modules=lambda: [("model.layers.0.self_attn.q_proj", module)]
        )
        strategy = AdaptiveSvdFtStrategy()
        collector = Collector()
        strategy._collector = collector
        context = SimpleNamespace(task_index=0, model=model)

        strategy.before_task(context)
        strategy.project_gradients(context)

        self.assertEqual(strategy.bases, {})
        self.assertEqual(len(collector.attached), 1)

    def test_rank_expansion_preserves_the_existing_lora_scaling(self) -> None:
        from sfor_cl.models.adapters import expanded_lora_scaling

        self.assertEqual(
            expanded_lora_scaling(previous_scaling=2.0, alpha=16, new_rank=10),
            2.0,
        )


if __name__ == "__main__":
    unittest.main()
