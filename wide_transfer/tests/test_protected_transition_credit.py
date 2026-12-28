import unittest

import numpy as np

from wide_transfer.protected_transition_credit import Experience, dividing_steps, renewal_policy


class RenewalTests(unittest.TestCase):
    def examples(self, length, period=5, shifted_reset=False):
        random = np.random.default_rng(1471)
        actions = random.integers(0, 2, size=(112, length))
        states = np.empty((112, length + 1), dtype=int)
        states[:, 0] = random.integers(0, 4 if shifted_reset else 8, size=112)
        gains = np.zeros(len(states))
        for step in range(length):
            following = (states[:, step] + actions[:, step]) % 8
            states[:, step + 1] = following
            if (step + 1) % period == 0:
                gains += following == 0
                if step < length - 1:
                    low = 4 if shifted_reset else 0
                    states[:, step + 1] = random.integers(low, 8, size=112)
        return Experience(tuple(range(8)), (0, 1), states, actions, gains)

    def test_terminal_credit_follows_inferred_cadence(self):
        examples = self.examples(23)
        cuts = dividing_steps(examples)
        self.assertEqual(cuts, (4, 9, 14, 19))
        self.assertTrue(all(type(step) is int for step in cuts))
        policy = renewal_policy(examples, cuts)
        self.assertEqual(policy[4, 7], 1)
        self.assertEqual(policy[4, 0], 0)
        self.assertTrue(np.all(policy[20:] == -1))

    def test_different_restarts_do_not_validate_the_renewal_hypothesis(self):
        self.assertEqual(dividing_steps(self.examples(23, shifted_reset=True)), ())


if __name__ == '__main__':
    unittest.main()
