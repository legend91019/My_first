import unittest

from sfor_cl.training.engine import ContinualEngine, EngineCallbacks
from sfor_cl.training.scheduler import optimizer_step_count


class FakeLoss:
    def __init__(self, events: list[str]) -> None:
        self.events = events

    def __truediv__(self, value: int) -> "FakeLoss":
        self.events.append(f"scale:{value}")
        return self

    def backward(self) -> None:
        self.events.append("backward")


class RecordingStrategy:
    def __init__(self, events: list[str]) -> None:
        self.events = events

    def on_sequence_start(self, context: object) -> None:
        self.events.append("sequence_start")

    def before_task(self, context: object) -> None:
        self.events.append("before_task")

    def augment_loss(self, loss: FakeLoss, context: object) -> FakeLoss:
        self.events.append("augment_loss")
        return loss

    def project_gradients(self, context: object) -> None:
        self.events.append("project_gradients")

    def before_optimizer_step(self, context: object) -> None:
        self.events.append("before_optimizer_step")

    def after_optimizer_step(self, context: object) -> None:
        self.events.append("after_optimizer_step")

    def after_task(self, context: object) -> None:
        self.events.append("after_task")


class FakeOptimizer:
    def __init__(self, events: list[str]) -> None:
        self.events = events

    def step(self) -> None:
        self.events.append("optimizer_step")

    def zero_grad(self) -> None:
        self.events.append("zero_grad")


class FakeScheduler:
    def __init__(self, events: list[str]) -> None:
        self.events = events

    def step(self) -> None:
        self.events.append("scheduler_step")


class OptimizerStepTest(unittest.TestCase):
    def test_scheduler_length_counts_optimizer_steps_after_accumulation(self) -> None:
        self.assertEqual(optimizer_step_count(10, epochs=2, accumulation=4), 6)

    def test_strategy_update_hooks_wrap_each_real_optimizer_step(self) -> None:
        events: list[str] = []
        callbacks = EngineCallbacks(
            batches=lambda task: tuple(range(5)),
            loss=lambda task, batch: FakeLoss(events),
            save_stage=lambda context: events.append("save_stage"),
            evaluate_stage=lambda context: events.append("evaluate_stage"),
            probe_step=lambda context: events.append("probe_step"),
        )
        engine = ContinualEngine(
            tasks=("task",),
            strategy=RecordingStrategy(events),
            optimizer=FakeOptimizer(events),
            scheduler=FakeScheduler(events),
            callbacks=callbacks,
            accumulation=2,
            epochs=1,
        )

        engine.run()

        self.assertEqual(events.count("optimizer_step"), 3)
        self.assertEqual(events.count("after_optimizer_step"), 3)
        self.assertEqual(events.count("probe_step"), 3)
        for index, event in enumerate(events):
            if event == "optimizer_step":
                self.assertEqual(events[index - 1], "before_optimizer_step")
                self.assertEqual(events[index + 1], "after_optimizer_step")
                self.assertEqual(events[index + 2], "scheduler_step")
        self.assertLess(events.index("save_stage"), events.index("evaluate_stage"))


if __name__ == "__main__":
    unittest.main()
