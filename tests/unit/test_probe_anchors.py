import unittest

import numpy as np

from sfor_cl.probes.anchors import select_unpadded_rows


class ProbeAnchorTest(unittest.TestCase):
    def test_padding_tokens_are_excluded_from_layer_inputs(self) -> None:
        values = np.array(
            [
                [[100.0, 100.0], [1.0, 2.0], [3.0, 4.0]],
                [[200.0, 200.0], [300.0, 300.0], [5.0, 6.0]],
            ]
        )
        attention_mask = np.array([[0, 1, 1], [0, 0, 1]])

        selected = select_unpadded_rows(values, attention_mask, limit=3)

        np.testing.assert_array_equal(
            selected, np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        )


if __name__ == "__main__":
    unittest.main()
