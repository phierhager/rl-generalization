"""Check history identification, serialization, time vetoes and acceptance gates."""

from collections import Counter
from itertools import product
import json
import unittest

from wide_transfer.decision_history import METHODS, fit, history_role, recipe, restore
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.feedback_role_scope import Scope
from wide_transfer.history_qualification import guard
from wide_transfer.history_repair_evaluation import verdict
from wide_transfer.history_repair_study import tuples
from wide_transfer.panel import REGIMES
from wide_transfer.triggered_audit_transfer import PHASES


class Hold:
    fallback, guards, table = 9, {}, {}

    def __init__(self):
        self.representation = self

    def start(self, observation):
        return observation

    def advance(self, _context, _action, observation):
        return observation

    def action(self, _context, _remaining, _abort=False):
        return 0


def comparison():
    records = [(history, action, .6 if action is None else .9 if action == history[0] else .2, fold)
               for history, action, fold, _ in product(((1,), (2,)), (None, 1, 2), (0, 1), range(4))]
    total, frequencies = {7: len(records)}, Counter({1: 20, 2: 20, 7: 40})
    return {method: fit({7: records}, total, frequencies, .25, 'fixture', method) for method in METHODS}, frequencies


class HistoricalResponseTest(unittest.TestCase):
    def test_chronological_history_learns_two_different_actions_at_same_cue(self):
        fits, frequencies = comparison()
        self.assertEqual(fits[METHODS[0]][1], ())
        rules, selected = fits[METHODS[-1]]
        self.assertEqual(selected, ((7, 'lag_1', 2),))
        ticket = tuples(json.loads(json.dumps(recipe(rules, selected, frequencies))))
        controller = restore(DeadlineController(Hold()), 12, 1, ticket)
        for signal in (1, 2):
            context = controller.representation.start(signal)
            context = controller.representation.advance(context, 0, 7)
            self.assertEqual(controller.action(context, 11), signal)

    def test_exact_veto_overrides_pooled_history(self):
        fits, frequencies = comparison()
        rules, selected = fits[METHODS[-1]]
        base = DeadlineController(Hold())
        candidate = restore(base, 12, 1, recipe(rules, selected, frequencies))
        role = ((7, 1), 1, 8, None)
        scope = Scope(frozenset(), frozenset({role}), frozenset({(11, 1, 8)}))
        controller = guard(base, candidate, 12, scope, True, history_role)
        initial = controller.representation.start((1, 0))
        veto = controller.representation.advance(initial, 0, (7, 8))
        self.assertEqual(controller.action(veto, 11), 0)
        later = controller.representation.advance(initial, 0, (1, 0))
        later = controller.representation.advance(later, 0, (7, 8))
        self.assertEqual(controller.action(later, 10), 1)

    def test_paired_gain_against_shuffled_histories_is_required_at_both_clocks(self):
        cells = [dict(family=family, regime=law, phase=phase, qualified=True, arm=METHODS[-1],
                      risk_pass=True, unconditional_pass=True, oracle_80=True, oracle_90=True, gain_lower=.15,
                      paired_gain_lower=.04, shuffled_gain_lower=.04, false_alarm_upper=.02,
                      fitted_historical_responses=10, response_use=.4)
                 for family, law, phase in product(('a', 'b', 'c'), (*REGIMES, 'aliased', 'misdirected'), PHASES)]
        cells.extend(dict(qualified=False, control_pass=True) for _ in range(2))
        self.assertTrue(verdict(cells)['passed'])
        for cell in cells:
            if cell['qualified'] and cell['regime'] == 'dynamics' and cell['family'] != 'a' and cell['phase'] == 'sampled':
                cell['shuffled_gain_lower'] = .01
        self.assertEqual(verdict(cells)['both_dynamics_pass'], 1)
        self.assertFalse(verdict(cells)['passed'])


if __name__ == '__main__':
    unittest.main()
