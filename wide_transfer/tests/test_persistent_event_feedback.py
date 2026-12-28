"""Protect the event grouping, retained state, and authenticated probe path."""

import json
import unittest
from itertools import product
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import persistent_event_feedback as feedback
from wide_transfer.recurrent_feedback_expansion import UnverifiedReset
from wide_transfer.recurrent_option_learning import ANY


class Reference:
    fallback, guards, table = 127, {}, {}

    def __init__(self):
        self.representation = self

    def start(self, observation):
        return observation

    def advance(self, context, action, observation):
        return observation

    def action(self, context, remaining, abort=False):
        return self.fallback if abort else 0


class PersistentEventFeedbackTests(unittest.TestCase):
    def test_grouping_uses_both_folds_and_tolerates_adjacent_arrivals(self):
        histories = []
        for first, second in product((0, 1), repeat=2):
            for _ in range(8):
                path = [0] * 37
                path[4 + first] = (12, 16)[first]
                path[11 + second] = (24, 28)[second]
                histories.append(path)
        training, validation = histories[::2], histories[1::2]
        self.assertEqual(feedback.disjoint_event_groups(training, validation), ())
        expected = ((12, 16), (24, 28))
        self.assertEqual(feedback.disjoint_event_groups(training, validation, tolerance=1), expected)
        self.assertEqual(feedback.disjoint_event_groups(training, [[0] * 37] * 16, tolerance=1), ())

    def test_shared_update_leaves_the_other_group_available_after_restoration(self):
        groups = ((12, 16), (24, 28))
        rules = {(36, 12, 24): 2, (36, 16, 28): 2, (36, 12, 28): 3}
        archived = ((ANY, (1,)),)
        stored = json.loads(json.dumps(feedback.encode_policy(groups, rules, archived)))
        _, control = feedback.make_builder(contextual=True)
        policy = control(Reference(), 40, stored, evidence=True)
        actions = []
        for first, second in ((12, 24), (16, 28)):
            context = policy.representation.start((0, 0))
            for observed in (first, second, 36):
                context = policy.representation.advance(context, 0, (observed, 0))
            self.assertEqual(policy.action(context, 8), 2)
            context = policy.representation.advance(context, 0, (12, 0))
            self.assertEqual(policy.action(context, 7), 1)
            context = policy.representation.advance(context, 0, (36, 0))
            actions.append(policy.action(context, 6))
            self.assertEqual(policy.action(context, 1), 127)
        self.assertEqual(actions, [2, 3])

    def test_unauthenticated_probe_interrupts_fitting(self):
        reader = SimpleNamespace(spent=0, interface=SimpleNamespace(horizon=10))
        capability = SimpleNamespace(catalogue=SimpleNamespace(ordinary='ordinary'))
        memory = feedback.EventMemory(((12, 16),))
        with patch.object(feedback, 'authenticated_reset', return_value=(None, .25, 2, False)) as reset:
            with self.assertRaises(UnverifiedReset):
                feedback.sample_assignments(None, reader, Reference(), capability, memory, (None, 2, 3),
                                            .25, None, 1000, 'unverified', pilot_resets=2, max_keys=12, max_fits=24)
        self.assertEqual(reset.call_count, 1)


if __name__ == '__main__':
    unittest.main()
