import unittest

from sfor_cl.config.schema import (
    BenchmarkConfig,
    EvaluationConfig,
    ExperimentConfig,
    MethodConfig,
    ProbeConfig,
    RootConfig,
    TaskConfig,
    TrainerConfig,
)
from sfor_cl.config.validate import ConfigError, validate_config


class ConfigValidationTest(unittest.TestCase):
    def test_paper_defaults_are_valid(self) -> None:
        config = RootConfig()

        validate_config(config)

        self.assertEqual(config.seed, 42)
        self.assertEqual(config.method.rank, 8)
        self.assertEqual(config.method.alpha, 16)
        self.assertEqual(config.trainer.effective_batch_size, 8)

    def test_mature_sfor_requires_rank_cap(self) -> None:
        config = RootConfig(
            method=MethodConfig(name="mature_sfor", rank=8, max_rank=None)
        )

        with self.assertRaisesRegex(ConfigError, "max_rank"):
            validate_config(config)

    def test_effective_batch_size_must_equal_eight_for_paper_run(self) -> None:
        config = RootConfig(
            trainer=TrainerConfig(micro_batch_size=3, gradient_accumulation_steps=2)
        )

        with self.assertRaisesRegex(ConfigError, "effective batch size"):
            validate_config(config)

    def test_task_metric_must_be_registered(self) -> None:
        config = RootConfig(
            benchmark=BenchmarkConfig(
                name="bad",
                tasks=(TaskConfig(name="task", metric="token_accuracy"),),
            )
        )

        with self.assertRaisesRegex(ConfigError, "token_accuracy"):
            validate_config(config)

    def test_unknown_mapping_key_is_rejected(self) -> None:
        from sfor_cl.config.load import config_from_mapping

        with self.assertRaisesRegex(ConfigError, "unknown"):
            config_from_mapping({"seed": 42, "unknown": True})

    def test_probe_and_evaluation_batch_sizes_must_be_positive(self) -> None:
        invalid_evaluation = RootConfig(evaluation=EvaluationConfig(batch_size=0))
        invalid_probe = RootConfig(probe=ProbeConfig(every_optimizer_steps=0))

        with self.assertRaisesRegex(ConfigError, "evaluation batch size"):
            validate_config(invalid_evaluation)
        with self.assertRaisesRegex(ConfigError, "probe interval"):
            validate_config(invalid_probe)

    def test_training_precision_must_be_explicitly_supported(self) -> None:
        config = RootConfig(trainer=TrainerConfig(precision="auto"))

        with self.assertRaisesRegex(ConfigError, "precision"):
            validate_config(config)

    def test_mechanism_trace_contract_fields_compose_and_validate(self) -> None:
        from sfor_cl.config.presets import compose_paper_config

        config = compose_paper_config(
            [
                "model=qwen3_8b_base",
                "benchmark=official_cl_benchmark_v3",
                "experiment.variant=mechanism_trace_v1",
                "experiment.max_tasks=2",
                "probe.anchor_samples=512",
                "probe.logit_anchor_samples=512",
                "probe.every_optimizer_steps=10",
                "probe.analysis_seed=1729",
                "probe.batch_size=2",
                "probe.trace_task_index=1",
            ]
        )

        self.assertEqual(config.experiment.max_tasks, 2)
        self.assertEqual(config.probe.anchor_samples, 512)
        self.assertEqual(config.probe.analysis_seed, 1729)
        self.assertEqual(config.probe.batch_size, 2)
        self.assertEqual(config.probe.trace_task_index, 1)

    def test_mistral_7b_base_alias_is_unquantized_and_loadable_as_a_preset(self) -> None:
        from sfor_cl.config.presets import compose_paper_config

        config = compose_paper_config(["model=mistral_7b_base"])

        self.assertEqual(config.model.alias, "mistral_7b_base")
        self.assertEqual(config.model.quantization, "none")

    def test_deferred_evaluation_and_sample_caps_validate(self) -> None:
        validate_config(
            RootConfig(
                experiment=ExperimentConfig(
                    stage_evaluation=False,
                    train_sample_cap=64,
                    test_sample_cap=32,
                )
            )
        )
        with self.assertRaisesRegex(ConfigError, "sample caps"):
            validate_config(
                RootConfig(experiment=ExperimentConfig(train_sample_cap=0))
            )


if __name__ == "__main__":
    unittest.main()
