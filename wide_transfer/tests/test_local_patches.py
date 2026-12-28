import unittest

import numpy as np

from wide_transfer.local_patch_effects import fit_local


SHAPE = (5, 6)


def push(row, col, background=0):
    before = np.zeros(SHAPE, dtype=np.uint64)
    before[row, col:col + 2] = (7, 3)
    before[4, 5] = background
    after = before.copy()
    after[row, col:col + 3] = (0, 7, 3)
    return before.ravel(), after.ravel()


class LocalPatchTests(unittest.TestCase):
    def test_patch_moves_to_a_new_board_location(self):
        training = [push(row, 0) for row in range(4)]
        verified = [push(row, 1) for row in range(4)]
        model = fit_local(training, verified, SHAPE)
        before, expected = push(2, 2, background=9)
        forecast, accepted = model.predict(before)
        self.assertTrue(accepted)
        np.testing.assert_array_equal(forecast, expected)

    def test_unobserved_local_configuration_abstains(self):
        training = [push(row, 0) for row in range(4)]
        model = fit_local(training, [push(row, 1) for row in range(4)], SHAPE)
        before, _ = push(2, 2)
        before[2 * SHAPE[1] + 3] = 4
        forecast, accepted = model.predict(before)
        self.assertFalse(accepted)
        np.testing.assert_array_equal(forecast, before)

    def test_validation_discards_a_context_with_nonlocal_change(self):
        training = [push(row, 0) for row in range(4)]
        verified = [push(row, 1) for row in range(4)]
        verified[0][1][-1] = 9
        self.assertIsNone(fit_local(training, verified, SHAPE))


if __name__ == "__main__":
    unittest.main()
