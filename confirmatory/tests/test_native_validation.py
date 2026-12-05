import unittest
from dataclasses import replace

import numpy as np

from confirmatory.benchmarks import Log
from confirmatory.learner import Encoding
from confirmatory.native_validation import audited_native_model, terminal_rule


class NativeValidationTests(unittest.TestCase):
    def test_terminal_rule_uses_the_separating_coordinate(self):
        states = np.array([[0.7, 0.1], [1.5, 0.2], [0.7, -0.5], [1.5, 0.6]])
        axis, threshold = terminal_rule(states, np.array([False, False, True, True]))
        self.assertEqual(axis, 1)
        self.assertLess(0.2, threshold)
        self.assertLess(threshold, 0.5)

    def test_estimates_paired_native_survival_and_rejects_an_invalid_audit(self):
        states = np.array([0.0, 0.3, 0.7, 0.9, -0.7, -0.9, 0.8, -0.8])[:, None]
        actions = np.array([1.0, 1.0, 1.0, 1.0, -1.0, -1.0, 0.0, 0.0])
        successors = states + 0.4 * actions[:, None]
        terminal = np.abs(successors[:, 0]) > 1.0
        data = Log(states, actions, successors, (~terminal).astype(float), terminal,
                   np.arange(len(states)), np.zeros(len(states), dtype=bool))
        audit = replace(data, episodes=data.episodes + len(states))
        model = audited_native_model(data, audit, np.zeros((1, 1)), 1.0)
        self.assertIsNotNone(model)
        self.assertIsNone(audited_native_model(data, replace(audit, terminated=~terminal), np.zeros((1, 1)), 1.0))
        encoding = Encoding(np.array([[0.0], [1e6]]), np.zeros(1), np.ones(1), np.array([-1.0, 0.0, 1.0]),
                            np.zeros((2, 3), dtype=bool))
        tables = np.array([[[1, 1]] * 4, [[2, 2]] * 4])
        gains = model.gains(tables, encoding)
        self.assertEqual(gains[0], 0.0)
        self.assertLess(gains[1], 0.0)


if __name__ == "__main__":
    unittest.main()
