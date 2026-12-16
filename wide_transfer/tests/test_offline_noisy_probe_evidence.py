import unittest
from random import Random

from wide_transfer.offline_noisy_probe_evidence import NoiseEnvelopeEvidence, category_upper, correctness_intervals
from wide_transfer.offline_protected_query_design import HORIZON, WORLDS


def protected_trace(rng, probe, truth):
    """Play a complete protected probe under independent noisy parity reports."""
    requested, offset, flip = probe
    played, sign, toggle = truth
    trace, successes, state, actual_state = [], 0, 0, 0
    for _ in range(HORIZON):
        parity = rng.getrandbits(1)
        reported = parity ^ (rng.random() < 0.00449)
        command = requested[reported ^ offset ^ state]
        successes += command == played[parity ^ sign ^ actual_state]
        state ^= command == flip
        actual_state ^= command == toggle
        trace.append((reported, command))
    return trace, max(0, successes - HORIZON + 2)


class NoiseEnvelopeTests(unittest.TestCase):
    def test_bounds_cover_known_readout_rates(self):
        world = WORLDS[0]
        path = ((0,0),(1,1),(0,1),(1,0),(0,1),(0,0),(1,1),(0,0),(1,1))
        bounds = tuple(correctness_intervals(path,world,(.01,.08)))
        for rate in (.01,.02,.04,.06,.08):
            fixed = tuple(correctness_intervals(path,world,(rate,rate)))
            probabilities = [category_upper(fixed,category) for category in range(3)]
            self.assertAlmostEqual(sum(probabilities),1.)
            for category, probability in enumerate(probabilities):
                self.assertLessEqual(probability,category_upper(bounds,category)+1e-12)

    def test_negative_evidence_alone_cannot_nominate(self):
        evidence = NoiseEnvelopeEvidence((.01,.05))
        evidence.log_wealth = {WORLDS[0]: 0.}
        self.assertTrue(evidence.observe(((0,3),)*9,0))
        self.assertIsNone(evidence.nominate())

    def test_impossible_payoff_rejects_every_model(self):
        evidence = NoiseEnvelopeEvidence((.01,.05))
        self.assertFalse(evidence.observe(((0,3),)*9,2))
        self.assertIsNone(evidence.nominate())

    def test_declared_laws_and_zero_payoff_placebo(self):
        for seed, truth in enumerate(WORLDS):
            with self.subTest(truth=truth):
                rng = Random(f'bounded-parity-engineering:{seed}')
                true = NoiseEnvelopeEvidence((0., .01))
                missing = NoiseEnvelopeEvidence((0., .01))
                for query in range(24):
                    trace, category = protected_trace(rng, WORLDS[query % len(WORLDS)], truth)
                    true.observe(trace, category)
                    missing.observe(trace, 0)
                    self.assertIn(truth, true.log_wealth)
                    self.assertIsNone(missing.nominate())
                self.assertEqual(true.nominate(), truth)

    def test_repeating_each_probe_exposes_a_phase_change(self):
        for seed, first in enumerate(WORLDS):
            with self.subTest(first=first):
                second = WORLDS[(seed + 4) % len(WORLDS)]
                rng = Random(f'bounded-parity-engineering:{seed}')
                paired = NoiseEnvelopeEvidence((0., .01))
                for query in range(24):
                    law = (first, second)[query % 2]
                    paired.observe(*protected_trace(rng, WORLDS[query // 2], law))
                self.assertFalse(paired.log_wealth)
                self.assertIsNone(paired.nominate())


if __name__ == '__main__':
    unittest.main()
