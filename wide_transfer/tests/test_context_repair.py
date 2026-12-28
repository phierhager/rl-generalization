"""Preserve randomized intervention coverage and repeated-controller semantics."""

from collections import Counter
from types import SimpleNamespace
import unittest

from wide_transfer.context_balanced_probes import Assignment, budget_shape
from wide_transfer.decision_history import ResponsePolicy
from wide_transfer.repeated_response import RepeatedResponsePolicy


class ConstantPolicy:
    fallback = 9

    def __init__(self):
        self.base = self
        self.representation = self

    def start(self, _observation):
        return None

    def action(self, _state, _remaining):
        return 0

    def advance(self, _state, _action, _observation):
        return None


class ContextRepairTest(unittest.TestCase):
    def test_partial_blocks_balance_each_observed_context_and_fold(self):
        actions = (None, 0, 1, 2)
        signals = {8: frozenset((3, 4))}
        assignment = Assignment((8,), actions, signals, 'balance-fixture', True)
        counts = {(token, fold): Counter() for token in (3, 4) for fold in (0, 1)}
        for index, (cue, prior, fold) in enumerate(assignment.schedule(10)):
            token = 3 if index % 7 < 3 else 4
            command = assignment.draw(cue, prior, fold, (2, token))
            group = counts[token, fold]
            group[command] += 1
            visits = [group[action] for action in actions]
            self.assertLessEqual(max(visits) - min(visits), 1)
        self.assertTrue(all(sum(group.values()) for group in counts.values()))

    def test_reset_assignment_and_repair_reserve(self):
        assignment = Assignment((8,), (None, 0), {8: frozenset((3, 4))}, 'reset-fixture', False)
        for cue, action, fold in assignment.schedule(10):
            self.assertIs(action, assignment.draw(cue, action, fold, (4,)))
        interface = SimpleNamespace(horizon=19, protected=(0, 1, 9), fallback=9)
        self.assertEqual(budget_shape(interface, 80, 319, (4, 5)), ((), 0))
        self.assertEqual(budget_shape(interface, 80, 320, (4, 5)), ((4,), 4))
        self.assertEqual(budget_shape(interface, 80, 560, (4, 5)), ((4, 5), 4))

    def test_later_entry_reuses_the_same_role_and_preserves_previous_command(self):
        for policy_class, expected in ((ResponsePolicy, 0), (RepeatedResponsePolicy, 2)):
            policy = policy_class(ConstantPolicy(), 12, 0, {8: (lambda _history: 3, {3: 2})})
            state = policy.start(0)
            state = policy.advance(state, 0, 8)
            self.assertEqual(policy.action(state, 11), 2)
            state = policy.advance(state, 2, 0)
            self.assertEqual(state.last_command, 2)
            state = policy.advance(state, 0, 8)
            self.assertEqual(policy.action(state, 9), expected)
            self.assertEqual(policy.action(state, 9, abort=True), policy.fallback)


if __name__ == '__main__':
    unittest.main()
