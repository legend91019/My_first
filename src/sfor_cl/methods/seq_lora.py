from sfor_cl.methods.base import NoOpStrategy


class SeqLoraStrategy(NoOpStrategy):
    """Sequential LoRA fine-tuning without retention protection."""

    adaptation = "lora"
    execution_mode = "sequential"
