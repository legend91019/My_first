from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class LoraBlock:
    a: NDArray[np.float32]
    b: NDArray[np.float32]
    alpha: float

    def __post_init__(self) -> None:
        if self.a.ndim != 2 or self.b.ndim != 2 or self.a.shape[0] != self.b.shape[1]:
            raise ValueError("LoRA block requires A=(rank,in) and B=(out,rank)")

    @property
    def rank(self) -> int:
        return int(self.a.shape[0])

    def forward_delta(self, value: NDArray[np.floating]) -> NDArray[np.float32]:
        scale = self.alpha / self.rank
        return (self.b @ (self.a @ np.asarray(value, dtype=np.float32)) * scale).astype(
            np.float32
        )


@dataclass(frozen=True, slots=True)
class CumulativeLora:
    blocks: tuple[LoraBlock, ...]
    trainable_index: int

    def __post_init__(self) -> None:
        if not self.blocks or not 0 <= self.trainable_index < len(self.blocks):
            raise ValueError("a cumulative adapter needs one declared trainable block")

    @property
    def cumulative_rank(self) -> int:
        return sum(block.rank for block in self.blocks)

    @property
    def trainable_blocks(self) -> tuple[bool, ...]:
        return tuple(index == self.trainable_index for index in range(len(self.blocks)))

    def forward_delta(self, value: NDArray[np.floating]) -> NDArray[np.float32]:
        return np.sum([block.forward_delta(value) for block in self.blocks], axis=0)

    def orthogonality_penalty(self) -> float:
        current = self.blocks[self.trainable_index].a.astype(np.float32)
        historical = [
            block.a.astype(np.float32)
            for index, block in enumerate(self.blocks)
            if index != self.trainable_index
        ]
        if not historical:
            return 0.0
        gram = current @ np.concatenate(historical, axis=0).T
        return float(np.square(gram).sum())
