import unittest

from sfor_cl.training.engine import ContinualEngine, EngineCallbacks, TaskRuntime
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

    def backward(self, loss: FakeLoss, context: object, divisor: int) -> None:
        del context
        self.events.append("backward")
        (loss / divisor).backward()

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
    def __init__(self, events: list[str], trace: list[int] | None = None) -> None:
        self.events = events
        self.trace = trace

    def step(self) -> None:
        if self.trace is not None:
            self.trace.append(len(self.trace) + 1)
        self.events.append("scheduler_step")


class OptimizerStepTest(unittest.TestCase):
    def test_after_backward_callback_runs_after_recomputation_window(self) -> None:
        events: list[str] = []

        callbacks = EngineCallbacks(
            batches=lambda task, epoch: (0,),
            planned_steps=lambda task: 1,
            build_task_runtime=lambda context, planned: TaskRuntime(
                FakeOptimizer(events), FakeScheduler(events), planned
            ),
            loss=lambda task, batch: FakeLoss(events),
            save_stage=lambda context: None,
            evaluate_stage=lambda context: None,
            after_backward=lambda context: events.append("after_backward"),
        )
        engine = ContinualEngine(
            tasks=("task",),
            strategy=RecordingStrategy(events),
            callbacks=callbacks,
            accumulation=1,
            epochs=1,
        )

        engine.run()

        self.assertLess(events.index("backward"), events.index("after_backward"))
        self.assertLess(
            events.index("after_backward"), events.index("project_gradients")
        )

    def test_scheduler_length_counts_optimizer_steps_after_accumulation(self) -> None:
        self.assertEqual(optimizer_step_count(10, epochs=2, accumulation=4), 6)

    def test_optimizer_and_scheduler_are_recreated_for_every_task(self) -> None:
        events: list[str] = []
        runtimes: list[TaskRuntime] = []
        scheduler_traces: list[list[int]] = []

        def build(context: object, planned: int) -> TaskRuntime:
            trace: list[int] = []
            scheduler_traces.append(trace)
            runtime = TaskRuntime(
                FakeOptimizer(events), FakeScheduler(events, trace), planned
            )
            runtimes.append(runtime)
            events.append(f"runtime:{context.task_name}:{planned}")
            return runtime

        callbacks = EngineCallbacks(
            batches=lambda task, epoch: tuple(range(3)),
            planned_steps=lambda task: 2,
            build_task_runtime=build,
            loss=lambda task, batch: FakeLoss(events),
            save_stage=lambda context: events.append("save_stage"),
            evaluate_stage=lambda context: events.append("evaluate_stage"),
            probe_step=lambda context: events.append("probe_step"),
        )
        engine = ContinualEngine(
            tasks=("task_a", "task_b"),
            strategy=RecordingStrategy(events),
            callbacks=callbacks,
            accumulation=2,
            epochs=1,
        )

        context = engine.run()

        self.assertEqual(len({id(item.optimizer) for item in runtimes}), 2)
        self.assertEqual(len({id(item.scheduler) for item in runtimes}), 2)
        self.assertEqual(scheduler_traces, [[1, 2], [1, 2]])
        self.assertEqual([item.planned_steps for item in runtimes], [2, 2])
        self.assertEqual(context.sequence_optimizer_step, 4)
        self.assertEqual(context.task_optimizer_step, 2)
        self.assertEqual(events.count("optimizer_step"), 4)
        self.assertEqual(events.count("after_optimizer_step"), 4)
        self.assertEqual(events.count("probe_step"), 4)
        for index, event in enumerate(events):
            if event == "optimizer_step":
                self.assertEqual(events[index - 1], "before_optimizer_step")
                self.assertEqual(events[index + 1], "after_optimizer_step")
                self.assertEqual(events[index + 2], "scheduler_step")
        for task_name in ("task_a", "task_b"):
            before_task = events.index(
                "before_task", events.index(f"runtime:{task_name}:2") - 1
            )
            runtime = events.index(f"runtime:{task_name}:2")
            backward = events.index("backward", runtime)
            project = events.index("project_gradients", backward)
            optimizer_step = events.index("optimizer_step", project)
            scheduler_step = events.index("scheduler_step", optimizer_step)
            after_task = events.index("after_task", scheduler_step)
            self.assertLess(before_task, runtime)
            self.assertLess(runtime, backward)
            self.assertLess(backward, project)
            self.assertLess(project, optimizer_step)
            self.assertLess(optimizer_step, scheduler_step)
            self.assertLess(scheduler_step, after_task)
        self.assertLess(events.index("evaluate_stage"), events.index("save_stage"))

    def test_engine_rejects_a_task_with_an_incorrect_step_plan(self) -> None:
        events: list[str] = []
        callbacks = EngineCallbacks(
            batches=lambda task, epoch: (0,),
            planned_steps=lambda task: 2,
            build_task_runtime=lambda context, planned: TaskRuntime(
                FakeOptimizer(events), FakeScheduler(events), planned
            ),
            loss=lambda task, batch: FakeLoss(events),
            save_stage=lambda context: None,
            evaluate_stage=lambda context: None,
        )
        engine = ContinualEngine(
            tasks=("task",),
            strategy=RecordingStrategy(events),
            callbacks=callbacks,
            accumulation=1,
            epochs=1,
        )

        with self.assertRaisesRegex(RuntimeError, "executed 1 task steps, expected 2"):
            engine.run()

    def test_training_wall_time_stops_before_evaluation(self) -> None:
        events: list[str] = []
        observed: dict[str, float] = {}

        def evaluate(context: object) -> None:
            observed["started"] = context.method_data["task_started_at"]
            observed["training_finished"] = context.method_data[
                "task_training_finished_at"
            ]
            events.append("evaluate")

        callbacks = EngineCallbacks(
            batches=lambda task, epoch: (0,),
            planned_steps=lambda task: 1,
            build_task_runtime=lambda context, planned: TaskRuntime(
                FakeOptimizer(events), FakeScheduler(events), planned
            ),
            loss=lambda task, batch: FakeLoss(events),
            save_stage=lambda context: events.append("save"),
            evaluate_stage=evaluate,
        )
        engine = ContinualEngine(
            tasks=("task",),
            strategy=RecordingStrategy(events),
            callbacks=callbacks,
            accumulation=1,
            epochs=1,
        )

        engine.run()

        self.assertGreaterEqual(observed["training_finished"], observed["started"])
        self.assertLess(events.index("after_task"), events.index("evaluate"))
        self.assertLess(events.index("evaluate"), events.index("save"))

    def test_engine_tracks_generic_auxiliary_forward_baseline(self) -> None:
        events: list[str] = []

        def loss(task: str, batch: int) -> FakeLoss:
            del task, batch
            engine.context.method_data["auxiliary_forwards"] += 1
            return FakeLoss(events)

        callbacks = EngineCallbacks(
            batches=lambda task, epoch: (0,),
            planned_steps=lambda task: 1,
            build_task_runtime=lambda context, planned: TaskRuntime(
                FakeOptimizer(events), FakeScheduler(events), planned
            ),
            loss=loss,
            save_stage=lambda context: None,
            evaluate_stage=lambda context: None,
        )
        engine = ContinualEngine(
            tasks=("task",),
            strategy=RecordingStrategy(events),
            callbacks=callbacks,
            accumulation=1,
            epochs=1,
        )
        engine.context.method_data["auxiliary_forwards"] = 5

        context = engine.run()

        self.assertEqual(context.method_data["task_auxiliary_start"], 5)

    def test_engine_records_history_check_only_after_strategy_after_task(self) -> None:
        events: list[str] = []
        observed: list[bool] = []
        callbacks = EngineCallbacks(
            batches=lambda task, epoch: (0,),
            planned_steps=lambda task: 1,
            build_task_runtime=lambda context, planned: TaskRuntime(
                FakeOptimizer(events), FakeScheduler(events), planned
            ),
            loss=lambda task, batch: FakeLoss(events),
            save_stage=lambda context: observed.append(
                context.method_data["history_check_passed"]
            ),
            evaluate_stage=lambda context: None,
        )
        engine = ContinualEngine(
            tasks=("task",),
            strategy=RecordingStrategy(events),
            callbacks=callbacks,
            accumulation=1,
            epochs=1,
        )

        engine.run()

        self.assertEqual(observed, [True])


if __name__ == "__main__":
    unittest.main()
