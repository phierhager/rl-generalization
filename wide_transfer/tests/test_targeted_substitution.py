"""Check held-out ranking agreement before any deployment audit."""

import unittest

import numpy as np

from wide_transfer.targeted_substitution import fit


class TargetedSubstitutionTest(unittest.TestCase):
    def test_repeated_ordering_survives_the_two_fit_splits(self):
        features = np.linspace(-1., 1., 64)
        rank = fit([(np.array([x, x * x]), x) for x in features])
        self.assertIsNotNone(rank)
        self.assertLess(rank.scores(np.array([-.5, .25])), rank.threshold)
        self.assertGreater(rank.scores(np.array([.5, .25])), rank.threshold)

    def test_direction_that_reverses_in_the_other_split_is_rejected(self):
        features = np.linspace(-1., 1., 64)
        samples = [(np.array([x, x * x]), x if i % 2 == 0 else -x) for i, x in enumerate(features)]
        self.assertIsNone(fit(samples))


if __name__ == "__main__":
    unittest.main()
