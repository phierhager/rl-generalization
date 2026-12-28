import json
import unittest

from online_study.learning import Controller, Representation
from wide_transfer.conditional_repair import edit, probe
from wide_transfer.conditional_repair_evaluation import Evaluation
from wide_transfer.conditional_repair_study import validate
from wide_transfer.conditional_repair_transfer import ARMS, run
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.envelope_panel import Family
from wide_transfer.scope_monitor_evaluation import LAWS
from wide_transfer.scope_monitor_transfer import ARMS as SCOPE_ARMS, run as run_scope
from wide_transfer.tests.test_repair_validation import ChallengeFixture
from wide_transfer.transport_learner import CheckedTrials


class RareOpening(ChallengeFixture):
    def __init__(self):
        super().__init__(10 ** 6, False)
        self.resets = 0

    def reset(self):
        super().reset()
        self.resets += 1
        self.observation = 2 if self.resets % 5 == 0 else 1
        return self.observation

    def step(self, action):
        if self.age == 0 and self.observation == 2 and action == 3:
            self.bonus = .45
        return super().step(action)


class ConditionalRepairTests(unittest.TestCase):
    def test_stop_at_unmatched_prefix_and_execute_only_the_matching_continuation(self):
        native = RareOpening()
        reference = DeadlineController(Controller(Representation(), 0, {(value,): (1,) * 14 for value in (0, 1, 2)}))
        outcome = probe(CheckedTrials(native), reference, (0, 2, 1, 3), 12, .25, lambda _: native.raw)
        self.assertTrue(outcome['supported'])
        self.assertAlmostEqual(outcome['means'][0], .4)
        self.assertAlmostEqual(outcome['means'][1], .85)
        self.assertGreater(outcome['stopped'], sum(outcome['samples']))
        self.assertEqual(outcome['attempts'], outcome['stopped'] + sum(outcome['samples']))
        self.assertLessEqual(outcome['interactions'], 12 * 15)
        baseline = ((0, 1, ()), (3, 1, ()))
        updated = edit(baseline, (outcome,))
        self.assertEqual(updated, ((0, 1, ((2, 3),)), (3, 1, ())))

    def test_no_supported_context_reproduces_the_original_repair_and_scope(self):
        reference = Controller(Representation(), 0, {(0,): (1,) * 14})
        for arm in ARMS:
            previous_world = ChallengeFixture(30000, False)
            previous = run_scope(previous_world, reference, 'conditional-match', .25, SCOPE_ARMS[1], lambda _: previous_world.raw)
            native = ChallengeFixture(30000, False)
            result = run(native, reference, 'conditional-match', .25, arm, lambda _: native.raw)
            context = result['repair'].pop('context')
            self.assertEqual(context['interactions'], 0)
            self.assertFalse(context['promoted'])
            self.assertEqual(result, previous)

    def test_shard_verification_detects_unapproved_conditional_promotion(self):
        reference = Controller(Representation(), 0, {(0,): (1,) * 14})
        panel = Evaluation('conditional-repair-fixture', {'fixture': Family(14)}, lambda _: LAWS,
                           lambda _family, _law, time, _seed: ChallengeFixture(time, False), lambda _: reference,
                           lambda _world, _: reference, lambda _family, _law: .25, lambda world, _: world.raw,
                           lambda _family, _law: 1.)
        identity = 'fixture', 'dynamics', 4
        row = json.loads(json.dumps(panel.case(*identity)))
        validate(panel, row, identity)
        row['arms'][ARMS[1]]['repair']['context']['promoted'] = True
        with self.assertRaisesRegex(ValueError, 'unauthorized policy'):
            validate(panel, row, identity)
