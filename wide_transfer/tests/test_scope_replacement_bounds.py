"""Verify that one stratified audit checks all relevant gain and harm contrasts."""

from unittest import TestCase

from wide_transfer.scope_replacement_bounds import certify
from wide_transfer.triggered_quota_audit import QuotaAudit


class ScopeReplacementBoundsTests(TestCase):
    def test_checks_gains_relative_to_the_reference_and_previous_scope(self):
        shared, candidate, incumbent = (.7,) * 180, (.9,) * 147, (.65,) * 40
        audit = QuotaAudit(390, 210, shared, candidate, incumbent, True, 0,
                           ((True,) * len(shared), (True,) * len(candidate)))
        result = certify(audit, (.25,) * 64, raw_floor=.25, gain_target=.35, relative_target=.04)
        self.assertTrue(result.approved)
        self.assertGreater(result.gain_lower, .35)
        self.assertGreater(result.relative_gain_lower, .04)
        adverse_reference = certify(audit, (.85,) * 64, raw_floor=.25, gain_target=.01, relative_target=.04)
        self.assertFalse(adverse_reference.approved)
        self.assertLess(adverse_reference.gain_lower, 0.)
        self.assertEqual(adverse_reference.relative_gain_lower, result.relative_gain_lower)

    def test_rare_extra_harm_can_veto_an_otherwise_improving_policy(self):
        shared, candidate, incumbent = (.76,) * 350, (.98,) * 139 + (0.,) * 8, (.4,) * 40
        audit = QuotaAudit(570, 220, shared, candidate, incumbent, True, 0,
                           ((True,) * len(shared), (True,) * len(candidate)))
        result = certify(audit, (.25,) * 64, raw_floor=.25, gain_target=.30, relative_target=.05)
        self.assertFalse(result.approved)
        self.assertGreater(result.gain_lower, .30)
        self.assertGreater(result.relative_gain_lower, .05)
        self.assertGreater(result.extra_harm_upper, .05)

    def test_diluting_harm_among_unchanged_commands_does_not_clear_conditional_gate(self):
        shared = (.6,) * 2500
        candidate = (.9,) * 1400 + (.9,) * 92 + (0.,) * 8
        incumbent = (.63,) * 100
        flags = ((False,) * len(shared), (False,) * 1400 + (True,) * 100)
        audit = QuotaAudit(4500, 2000, shared, candidate, incumbent, True, 0, flags)
        reference = (.6,) * 950 + (.25,) * 50
        result = certify(audit, reference, raw_floor=.25, gain_target=.02, relative_target=.02)
        self.assertGreater(result.gain_lower, .02)
        self.assertGreater(result.relative_gain_lower, .02)
        self.assertLess(result.harm_upper, .05)
        self.assertLess(result.extra_harm_upper, .05)
        self.assertGreater(result.exposure_harm_margin, 0.)
        self.assertFalse(result.approved)
