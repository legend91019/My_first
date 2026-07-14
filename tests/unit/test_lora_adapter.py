import unittest

import numpy as np

from sfor_cl.models.lora import CumulativeLora, LoraBlock


class LoraAdapterTest(unittest.TestCase):
    def test_cumulative_lora_sums_historical_and_current_blocks(self) -> None:
        first = LoraBlock(
            a=np.array([[1.0, 0.0]], dtype=np.float32),
            b=np.array([[2.0], [0.0]], dtype=np.float32),
            alpha=1.0,
        )
        second = LoraBlock(
            a=np.array([[0.0, 1.0]], dtype=np.float32),
            b=np.array([[0.0], [3.0]], dtype=np.float32),
            alpha=1.0,
        )
        adapter = CumulativeLora((first, second), trainable_index=1)

        result = adapter.forward_delta(np.array([4.0, 5.0], dtype=np.float32))

        np.testing.assert_array_equal(result, np.array([8.0, 15.0], dtype=np.float32))
        self.assertEqual(adapter.cumulative_rank, 2)
        self.assertEqual(adapter.trainable_blocks, (False, True))

    def test_new_block_penalty_is_zero_when_a_rows_are_orthogonal(self) -> None:
        historical = LoraBlock(
            np.array([[1.0, 0.0]], dtype=np.float32),
            np.ones((2, 1), dtype=np.float32),
            1.0,
        )
        current = LoraBlock(
            np.array([[0.0, 1.0]], dtype=np.float32),
            np.ones((2, 1), dtype=np.float32),
            1.0,
        )

        adapter = CumulativeLora((historical, current), trainable_index=1)

        self.assertEqual(adapter.orthogonality_penalty(), 0.0)


if __name__ == "__main__":
    unittest.main()
