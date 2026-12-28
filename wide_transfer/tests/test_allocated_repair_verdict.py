from itertools import product
import unittest

from wide_transfer.allocated_repair import ARMS
from wide_transfer.allocated_repair_evaluation import verdict
from wide_transfer.guarded_evaluation import ALIAS
from wide_transfer.panel import REGIMES
from wide_transfer.scope_monitor_evaluation import MISDIRECTED
from wide_transfer.triggered_audit_transfer import PHASES


def fields():
    cells = [dict(family=family, regime=law, phase=phase, arm=arm, qualified=True, risk_pass=True,
                  gain_lower=.10, paired_gain_lower=.05, approved_repairs=128, paired_audit_savings_lower=1500,
                  paired_feedback_gain_lower=.05, false_alarm_upper=.01, unconditional_pass=True,
                  oracle_80=True, oracle_90=False)
             for family, law, phase, arm in product(('a', 'b', 'c'), (*REGIMES, ALIAS, MISDIRECTED), PHASES, ARMS)]
    return [*cells, dict(qualified=False, control_pass=True), dict(qualified=False, control_pass=True)]


class AllocationVerdictChecks(unittest.TestCase):
    def test_both_clocks_must_meet_gain_and_harm(self):
        cells = fields()
        self.assertTrue(verdict(cells)['passed'])
        target = next(cell for cell in cells if cell['family'] == 'b' and cell['regime'] == 'actions'
                      and cell['phase'] == PHASES[0] and cell['arm'] == ARMS[2])
        target['risk_pass'] = False
        result = verdict(cells)
        self.assertTrue(result['component_pass'])
        self.assertFalse(result['passed'])
        self.assertEqual(result['joint_80'], 14)
        with self.assertRaises(ValueError):
            verdict([cell for cell in cells if cell is not target])

    def test_component_passes_must_overlap_in_two_families(self):
        cells = fields()
        for cell in cells:
            if not cell['qualified'] or cell['regime'] != 'dynamics':
                continue
            if cell['arm'] == ARMS[1] and cell['family'] == 'c':
                cell['paired_audit_savings_lower'] = 0.
            if cell['arm'] == ARMS[2] and cell['family'] == 'a':
                cell['paired_feedback_gain_lower'] = 0.
        result = verdict(cells)
        self.assertEqual(result['audit_families_pass'], 2)
        self.assertEqual(result['fit_families_pass'], 2)
        self.assertEqual(result['same_families_pass'], 1)
        self.assertFalse(result['component_pass'])
