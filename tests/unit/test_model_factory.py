from types import SimpleNamespace

from sfor_cl.models.factory import build_model_load_options, prepare_model_for_training


class _FakeTrainingModel:
    def __init__(self) -> None:
        self.config = SimpleNamespace(use_cache=True)
        self.gradient_checkpointing_enabled = False
        self.input_grads_enabled = False

    def gradient_checkpointing_enable(self) -> None:
        self.gradient_checkpointing_enabled = True

    def enable_input_require_grads(self) -> None:
        self.input_grads_enabled = True


def test_prepare_model_for_training_enables_memory_saving_training_mode() -> None:
    model = _FakeTrainingModel()

    prepared = prepare_model_for_training(model)

    assert prepared is model
    assert model.config.use_cache is False
    assert model.gradient_checkpointing_enabled is True
    assert model.input_grads_enabled is True


def test_model_load_options_use_low_memory_loading_for_cuda() -> None:
    options = build_model_load_options("bf16", cuda_available=True)

    assert options["low_cpu_mem_usage"] is True
    assert options["device_map"] == "auto"
