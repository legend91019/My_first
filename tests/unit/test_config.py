import unittest

from sfor_cl.config.schema import (
    BenchmarkConfig,
    MethodConfig,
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
            trainer=TrainerConfig(
                micro_batch_size=3, gradient_accumulation_steps=2
            )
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


if __name__ == "__main__":
    unittest.main()
