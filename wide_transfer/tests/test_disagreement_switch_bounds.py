"""Check local replacement gain and separate shared/changed raw loss evidence."""

from unittest import TestCase

from wide_transfer.disagreement_switch_bounds import certify
from wide_transfer.fixed_disagreement_audit import AuditEpisode


def records(candidate, disagreement, value, count):
    return [AuditEpisode(candidate, disagreement, value, max(.25, value), time) for time in range(count)]


class SwitchBoundsTests(TestCase):
    def test_safe_replacement_can_remove_harm_from_a_fallible_incumbent(self):
        shared = records(False, False, .5, 596) + records(True, False, .5, 596) + records(True, False, 0., 8)
        candidate = records(True, True, .9, 400)
        incumbent = records(False, True, .35, 320) + records(False, True, 0., 80)
        result = certify(shared + candidate + incumbent, raw_floor=.25, gain_target=.15)
        self.assertTrue(result.approved)
        self.assertGreater(result.shared_harm_upper, 8. / 1200.)
        self.assertLess(result.harm_upper, .05)
        self.assertGreater(result.gain_lower, .15)

    def test_harm_on_unchanged_paths_still_counts_against_a_switch(self):
        shared = records(False, False, .5, 540) + records(True, False, .5, 540) + records(True, False, 0., 120)
        changed = records(True, True, .9, 400) + records(False, True, .35, 400)
        result = certify(shared + changed, raw_floor=.25, gain_target=.10)
        self.assertGreater(result.gain_lower, .10)
        self.assertLess(result.changed_harm_upper, .05)
        self.assertGreater(result.harm_upper, .05)
        self.assertFalse(result.approved)

    def test_low_marginal_harm_does_not_certify_a_hazardous_changed_continuation(self):
        shared = records(False, False, .5, 4800) + records(True, False, .5, 4800)
        changed = records(True, True, .99, 180) + records(True, True, 0., 20) + records(False, True, .25, 200)
        result = certify(shared + changed, raw_floor=.25, gain_target=.01)
        self.assertGreater(result.gain_lower, .01)
        self.assertLess(result.harm_upper, .05)
        self.assertGreater(result.changed_harm_upper, .10)
        self.assertFalse(result.approved)

    def test_identical_paths_do_not_certify_positive_gain(self):
        shared = records(False, False, .5, 500) + records(True, False, .5, 500)
        result = certify(shared, raw_floor=.25, gain_target=.01)
        self.assertEqual(result.disagreement_lower, 0.)
        self.assertLessEqual(result.gain_lower, 0.)
        self.assertFalse(result.approved)
