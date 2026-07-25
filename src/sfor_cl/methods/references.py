from sfor_cl.methods.base import NoOpStrategy


class PerTaskFtStrategy(NoOpStrategy):
    adaptation = "full"
    execution_mode = "per_task"


class MtlStrategy(NoOpStrategy):
    adaptation = "full"
    execution_mode = "joint"


class PerTaskLoraStrategy(NoOpStrategy):
    adaptation = "lora"
    execution_mode = "per_task"


class MtlLoraStrategy(NoOpStrategy):
    adaptation = "lora"
    execution_mode = "joint"
