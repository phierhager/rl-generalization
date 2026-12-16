"""Compare the exact first-lease analysis with direct frozen score evaluation."""

from collections import defaultdict
from itertools import product
from math import log
import unittest

from online_split_audit import log_evidence, lower_mean
from wide_transfer.return_monitor_false_alarm import FLOOR, RETURN_TAIL, TAIL, alarm_probability, proofs


class ReturnMonitorFalseAlarmTest(unittest.TestCase):
    def test_first_audit_proof_matches_bisection_over_binary_paths(self):
        count, rate = 8, .6
        expected = defaultdict(float)
        for sequence in product((0, 1), repeat=count):
            probability = rate ** sum(sequence) * (1 - rate) ** (count - sum(sequence))
            for n, value in enumerate(sequence, 1):
                if value and lower_mean(sequence[:n], TAIL) > 0:
                    expected[(n, sum(sequence[:n]))] += probability
                    break
        actual = {(n, hits): probability for n, hits, probability in proofs(rate, count)}
        self.assertEqual(actual.keys(), expected.keys())
        for key in expected:
            self.assertAlmostEqual(actual[key], expected[key])

    def test_alarm_probability_matches_sequential_score_crossing(self):
        count, rate, anchor = 8, .6, .8
        probability = 0.
        for sequence in product((0, 1), repeat=count):
            losses = [(1 - hit) * (1 - FLOOR) for hit in sequence]
            if any(log_evidence(losses[:n], (1 - anchor) * (1 - FLOOR)) > -log(RETURN_TAIL)
                   for n in range(1, count + 1)):
                hits = sum(sequence)
                probability += rate ** hits * (1 - rate) ** (count - hits)
        self.assertAlmostEqual(alarm_probability(rate, count, anchor), probability)
        self.assertGreater(probability, 0.)


if __name__ == "__main__":
    unittest.main()
