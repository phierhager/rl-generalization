from dataclasses import replace
from random import Random
import unittest

from wide_transfer.fixed_disagreement_audit import AuditEpisode
from wide_transfer.gain_allocation import ARMS, AllocatedGate, AuditTrace, gain_score, verify
from wide_transfer.protected_prefix_evidence import audit_prefix, certificate


def trial_records(arm, *, unsafe=False):
    floor, alpha, maximum, seed = .24, .0125, 320, 'allocation-check'
    rng = Random(seed)
    gate = AllocatedGate(floor, alpha, arm, reject_unsafe=unsafe)
    episodes, probabilities = [], []
    approved, rejected, first_gain, first_harm = False, False, None, None
    for step in range(1, maximum + 1):
        probability = gate.probability()
        candidate = rng.random() < probability
        raw = (0. if unsafe else .64) if candidate else floor
        episode = AuditEpisode(candidate, True, raw, max(floor, raw), step)
        episodes.append(episode)
        probabilities.append(probability)
        approved = gate.add(episode, probability)
        rejected = gate.rejected()
        if first_gain is None and gate.approve(gate.gain_wealth):
            first_gain = step
        if first_harm is None and all(gate.approve(wealth) for wealth in (gate.harm_wealth, gate.exposed_wealth)):
            first_harm = step
        if approved or rejected:
            break
    trace = AuditTrace(tuple(episodes), tuple(probabilities), approved and not rejected, rejected,
                       first_gain, first_harm, gate.certificate())
    return trace, (maximum, seed, floor, alpha, arm)


class GainAllocationChecks(unittest.TestCase):
    def test_unequal_assignment_preserves_expected_relative_gain(self):
        for probability in (.5, .8):
            positive, lower = gain_score(.5, True, True, .24, probability)
            negative, other = gain_score(.48, False, True, .24, probability)
            self.assertAlmostEqual(probability * positive + (1. - probability) * negative, .02)
            self.assertEqual(lower, other)
            self.assertGreaterEqual(min(positive, negative), lower)
            self.assertEqual(gain_score(.5, True, False, .24, probability)[0], 0.)

    def test_balanced_audit_reproduces_existing_evidence_on_same_outcomes(self):
        trace, arguments = trial_records(ARMS[0])
        _, _, floor, alpha, _ = arguments
        self.assertTrue(trace.approved)
        self.assertEqual(audit_prefix(trace.episodes, floor, alpha).joint, trace.episodes[-1].finished)
        existing = certificate(trace.episodes, floor, alpha)
        self.assertEqual(existing['lower_gain'], trace.proof['gain_lower'])
        self.assertEqual(existing['conditional_harm_upper'], trace.proof['exposed_harm_upper'])
        verify(trace, *arguments)

    def test_adaptive_assignment_and_early_rejection_replay(self):
        trace, arguments = trial_records(ARMS[-1])
        self.assertTrue(trace.approved)
        self.assertEqual({.5, .8}, set(trace.probabilities))
        verify(trace, *arguments)
        with self.assertRaises(ValueError):
            verify(replace(trace, probabilities=(.8, *trace.probabilities[1:])), *arguments)
        unsafe, arguments = trial_records(ARMS[-1], unsafe=True)
        self.assertTrue(unsafe.rejected)
        self.assertFalse(unsafe.approved)
        self.assertLess(len(unsafe.episodes), 20)
        verify(unsafe, *arguments, reject_unsafe=True)
