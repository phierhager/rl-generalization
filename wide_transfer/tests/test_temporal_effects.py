import unittest

import numpy as np

from wide_transfer.temporal_effects import DURATIONS, TemporalEffects


class TemporalEffectsTests(unittest.TestCase):
    def test_direct_effects_capture_duration_dependent_responses(self):
        rng = np.random.default_rng(16)
        examples = {duration: [] for duration in DURATIONS}
        for duration in DURATIONS:
            for _ in range(3):
                states, controls = rng.uniform(-2, 2, 160), rng.integers(0, 2, 160)
                examples[duration].append([(np.array([state]), action,
                                             np.array([state + (2 * action - 1) * .025 * duration ** 1.5]))
                                            for state, action in zip(states, controls, strict=True)])
        goals = ([np.zeros(1)] * 8, [np.zeros(1)] * 8)
        fit = TemporalEffects(examples, goals, [[-1], [1]])
        self.assertTrue(fit.valid)
        self.assertEqual(fit.held_out[1, False], fit.held_out[1, True])
        self.assertLess(fit.held_out[8, True], fit.held_out[8, False])
        action, duration = fit.plan(np.array([.3]), 12, True)
        self.assertEqual(action, 0)
        self.assertLess(duration, 12)


if __name__ == "__main__":
    unittest.main()
