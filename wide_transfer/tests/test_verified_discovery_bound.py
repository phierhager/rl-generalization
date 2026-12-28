"""Check the exact discovery calculation against small explicit tasks."""

from fractions import Fraction
from itertools import product
import unittest

from wide_transfer.verified_discovery_bound import cost_counts, gain_fractions


class VerifiedDiscoveryBoundTest(unittest.TestCase):
    def test_cost_distribution_matches_explicit_search(self):
        for blocks in ((3,), (1, 2), (2, 1), (1, 1, 2), (2, 2, 1)):
            for cutoff in (0, 6, 29, 64):
                with self.subTest(blocks=blocks, cutoff=cutoff):
                    expected = [0] * (cutoff + 1)
                    for target in product((0, 1, 2), repeat=sum(blocks)):
                        depth, cost = 0, 0
                        for block in blocks:
                            for guess in product((0, 1, 2), repeat=block):
                                cost += block
                                if guess == target[depth:depth + block]:
                                    break
                                cost += depth
                            depth += block
                        if cost <= cutoff:
                            expected[cost] += 1
                    self.assertEqual(cost_counts(3, blocks, cutoff), expected)

    def test_clocks_include_first_verified_success(self):
        self.assertEqual(gain_fractions(2, [2], 2, 7), (Fraction(1, 2), Fraction(3, 4), None))
        self.assertEqual(gain_fractions(2, [2], 7, 8), (Fraction(7, 8), Fraction(1), 8))


if __name__ == "__main__":
    unittest.main()
