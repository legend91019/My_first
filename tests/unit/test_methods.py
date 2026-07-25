import unittest
from types import SimpleNamespace

import numpy as np

from sfor_cl.methods.base_svd import BaseSvdStrategy
from sfor_cl.methods.ewc import EwcState, EwcStrategy
from sfor_cl.methods.registry import create_method


class MethodTest(unittest.TestCase):
    def test_ewc_penalty_uses_fisher_weighted_distance(self) -> None:
        state = EwcState(
            means={"a": np.array([1.0, 2.0], dtype=np.float32)},
            fisher={"a": np.array([2.0, 3.0], dtype=np.float32)},
        )

        penalty = state.penalty({"a": np.array([2.0, 0.0], dtype=np.float32)})

        self.assertAlmostEqual(penalty, 14.0)

    def test_ewc_retains_every_historical_task_state(self) -> None:
        states = [
            EwcState(
                means={"a": np.array([1.0], dtype=np.float32)},
                fisher={"a": np.array([2.0], dtype=np.float32)},
            ),
            EwcState(
                means={"a": np.array([3.0], dtype=np.float32)},
                fisher={"a": np.array([4.0], dtype=np.float32)},
            ),
        ]
        strategy = EwcStrategy()
        context = SimpleNamespace(
            task_name="task_1",
            method_data={"fisher_estimator": lambda task: states.pop(0)},
        )

        strategy.after_task(context)
        context.task_name = "task_2"
        strategy.after_task(context)

        self.assertEqual(len(strategy.states), 2)
        restored = EwcStrategy()
        restored.load_state_dict(strategy.state_dict())
        self.assertEqual(len(restored.states), 2)

    def test_base_svd_rejects_current_task_feature_source(self) -> None:
        with self.assertRaisesRegex(ValueError, "historical"):
            BaseSvdStrategy(feature_source="current")

    def test_all_paper_methods_are_registered(self) -> None:
        for name in (
            "seqft",
            "ewc",
            "base_svd",
            "olora",
            "sfor",
            "mature_sfor",
            "sd_lora",
        ):
            with self.subTest(name=name):
                self.assertIsNotNone(create_method(name))

    def test_sfor_strategies_are_not_noop_placeholders(self) -> None:
        sfor = create_method("sfor")
        mature = create_method("mature_sfor")

        self.assertTrue(sfor.protects_b)
        self.assertTrue(sfor.projects_a)
        self.assertTrue(sfor.applies_wrp)
        self.assertTrue(mature.bounded_growth)


if __name__ == "__main__":
    unittest.main()
