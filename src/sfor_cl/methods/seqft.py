from sfor_cl.methods.base import NoOpStrategy


class SeqFtStrategy(NoOpStrategy):
    """Sequential full-parameter fine-tuning without protection."""

    adaptation = "full"
    execution_mode = "sequential"
