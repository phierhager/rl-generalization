from unittest import TestCase

from wide_transfer.scope_shift_monitor import ScopeAudit
from wide_transfer.withdrawal_change_evidence import WithdrawalChangeEvidence


class WithdrawalChangeEvidenceTests(TestCase):
    def test_late_increase_is_detected(self):
        watch = WithdrawalChangeEvidence(ScopeAudit(120, 36, .42))
        before = [i % 10 < 3 for i in range(73)]
        after = [i % 10 < 8 for i in range(96)]
        self.assertFalse(any(map(watch.add, before)))
        self.assertTrue(any(map(watch.add, after)))

    def test_stable_or_decreasing_paths_remain_active(self):
        stable = [i % 5 < 2 for i in range(120)]
        lower = [i % 10 < 1 for i in range(120)]
        watch = WithdrawalChangeEvidence(ScopeAudit(120, 48, .53))
        self.assertFalse(any(map(watch.add, (*stable, *lower))))
