import unittest

import numpy as np

from wide_transfer.nonrepeating_transition_credit import Nonrepeating, centered_visits
from wide_transfer.protected_transition_credit import Experience


class ConditionalAssignmentTests(unittest.TestCase):
    def test_logger_does_not_repeat_a_command(self):
        logger = Nonrepeating((1, 3, 4), 9, 'fixed logger seed')
        previous = logger.start(0)
        for _ in range(30):
            action = logger.action(previous, 10)
            self.assertNotEqual(action, previous)
            previous = logger.advance(previous, action, 0)
        self.assertEqual(logger.action(previous, 10, abort=True), 9)

    def test_forbidden_command_is_zero_in_the_second_step_contrast(self):
        states = np.array([[0, 1, 2], [0, 1, 2]])
        actions = np.array([[0, 1], [0, 2]])
        experience = Experience((1, 2, 3), (4, 5, 6), states, actions, np.zeros(2))
        feature = centered_visits(experience)
        np.testing.assert_allclose(feature[:, 0], [[2/3, -1/3, -1/3]]*2)
        np.testing.assert_allclose(feature[:, 1], [[0, .5, -.5], [0, -.5, .5]])
        np.testing.assert_allclose(feature[:, 1].mean(axis=0), 0)


if __name__ == '__main__':
    unittest.main()
