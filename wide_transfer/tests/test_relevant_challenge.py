import json
import unittest
from dataclasses import asdict

from wide_transfer.challenge_assay import measure
from wide_transfer.relevant_challenge import (
    ARMS, SECONDARY_PAIRS, complete, decide, repeated_commands, secondary_control,
)
from wide_transfer.relevant_challenge_study import check_secondary
from wide_transfer.repair_challenge_validation import ASSAY_ALPHA
from wide_transfer.repair_stress import options


class RelevantChallengeTest(unittest.TestCase):
    def setUp(self):
        self.available = tuple((age, action) for age in (0, 5, 10) for action in (1, 2, 3))
        self.control, self.other = (((0, action, ()), (10, action, ())) for action in (2, 3))
        self.plan = ((0, 2, ((7, 3),)), (5, None, ()), (10, 2, ((7, 3),)))

    def test_complete_policy_keeps_early_and_late_feedback(self):
        revised = complete(self.plan, options(self.plan), self.available)
        self.assertEqual(revised, (self.plan[0], (5, 2, ()), self.plan[2]))
        self.assertEqual(repeated_commands(revised, self.available), (2, 3))
        self.assertIsNone(complete(revised, options(revised), self.available))

    def test_only_matching_controls_supply_challenge_evidence(self):
        revised = complete(self.plan, options(self.plan), self.available)
        compatible = ((0, 2, ()), (5, 2, ()), (10, 2, ()))
        metadata = dict(available=self.available, base_options=2,
                        global_assay=dict(control=self.control, supported=True), secondary=None,
                        bank=tuple(dict(plan=plan, mean=value, challenge_min=.4)
                                   for plan, value in ((self.plan, .64), (compatible, .58), (revised, .82))))
        self.assertEqual(secondary_control((self.plan, compatible, revised), self.available,
                                           (self.control, self.other), self.control), self.other)
        self.assertEqual(decide(metadata, ARMS[0], .3), self.plan)
        self.assertEqual(decide(metadata, ARMS[1], .3), revised)
        self.assertEqual(decide(metadata, ARMS[2], .3), compatible)
        metadata['secondary'] = dict(control=self.other, result=dict(positive_effect_p=.004))
        self.assertEqual(decide(metadata, ARMS[2], .3), revised)
        serialized = json.loads(json.dumps(metadata))
        self.assertEqual(decide(serialized, ARMS[2], .3), serialized['bank'][-1]['plan'])
        metadata['bank'][-1]['challenge_min'] = .2
        self.assertEqual(decide(metadata, ARMS[2], .3), self.plan)

    def test_unavailable_control_cannot_support_a_repeated_command(self):
        plan = ((0, 5, ()), (10, 5, ()))
        metadata = dict(available=self.available, base_options=1,
                        global_assay=dict(control=self.control, supported=True), secondary=None,
                        bank=(dict(plan=plan, mean=.7, challenge_min=.5),))
        self.assertEqual(decide(metadata, ARMS[0], .3), plan)
        self.assertIsNone(decide(metadata, ARMS[2], .3))

    def test_secondary_statistics_replay_from_binary_outcome_counts(self):
        ordinary = [True] + [False] * (SECONDARY_PAIRS - 1)
        challenged = [False] + [True] * (SECONDARY_PAIRS - 1)
        result = asdict(measure(ordinary, challenged, ASSAY_ALPHA))
        check_secondary(result)
        with self.assertRaises(ValueError):
            check_secondary(dict(result, positive_effect_p=.5))
