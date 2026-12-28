"""Verify the interaction limit, absolute evidence, and mode mismatch handling."""

import unittest

from wide_transfer.absolute_lease_audit import Observation, ProtectedModes, certify, longest_feasible_lease, pressure_design


class AbsoluteLeaseAuditTest(unittest.TestCase):
    def setUp(self):
        self.catalogue = ProtectedModes('ordinary', ('ordinary', 'test'), ((.994, .006), (0., 1.)), (0., 1.))

    def audit(self, observation, *, allowance=1000, catalogue=True):
        calls = []

        def collect(mode, phase, index):
            calls.append((mode, phase, index))
            return observation

        proof = certify(self.catalogue if catalogue else None, collect, baseline=.25, episode_cap=4,
                        remaining=allowance, lease=100, seed='lease-fixture', ordinary_trials=32)
        return proof, calls

    def test_requires_full_pressure_and_positive_gain(self):
        approval, calls = self.audit(Observation(.75, 4, True))
        self.assertTrue(approval.approved)
        self.assertEqual(approval.required_pressure_resets, len(approval.pressure))
        self.assertEqual(len(approval.ordinary), 32)
        self.assertTrue(all(mode == 'test' for mode, _, _ in calls[:approval.required_pressure_resets]))
        self.assertEqual(approval.interactions, 4 * len(calls))
        flat, _ = self.audit(Observation(.25, 4, True))
        self.assertEqual(flat.status, 'gain_unresolved')

    def test_withholds_before_interacting_without_a_complete_plan(self):
        missing, absent_calls = self.audit(Observation(.75, 4, True), catalogue=False)
        limited, budget_calls = self.audit(Observation(.75, 4, True), allowance=20)
        self.assertEqual(missing.status, 'no_protected_model')
        self.assertEqual(limited.status, 'budget')
        self.assertEqual(absent_calls, [])
        self.assertEqual(budget_calls, [])

    def test_rejects_bad_capability_and_harm(self):
        mismatch, calls = self.audit(Observation(.75, 4, False))
        self.assertEqual(mismatch.status, 'mode_mismatch')
        self.assertEqual(len(calls), 1)
        loss, calls = self.audit(Observation(0., 4, True))
        self.assertEqual(loss.status, 'probe_loss')
        self.assertEqual(len(calls), 1)

    def test_lease_reserves_both_audit_and_operating_interactions(self):
        chosen = longest_feasible_lease(self.catalogue, remaining=1000, episode_cap=4,
                                        max_lease=380, ordinary_reserve=24)
        self.assertGreater(chosen.service_episodes, 1)
        self.assertEqual(chosen.audit_allowance + 2 * 4 * chosen.service_episodes, 1000)
        self.assertLessEqual(4 * (chosen.required_pressure_resets + 24), chosen.audit_allowance)
        longer = chosen.service_episodes + 1
        required = pressure_design(self.catalogue, longer, .05, .95, .0125).required_trials
        self.assertGreater(required + 24 + 2 * longer, 1000 // 4)

    def test_anytime_gain_can_finish_with_smaller_reserve(self):
        layout = pressure_design(self.catalogue, 100, .05, .95, .0125)
        allowance = 4 * (layout.required_trials + 24)
        proof = certify(self.catalogue, lambda *_: Observation(.75, 4, True), baseline=.25,
                        episode_cap=4, remaining=allowance, lease=100, seed='adaptive-lease-fixture',
                        ordinary_reserve=24)
        self.assertTrue(proof.approved)
        self.assertLess(len(proof.ordinary), 24)
        self.assertLess(proof.interactions, allowance)
