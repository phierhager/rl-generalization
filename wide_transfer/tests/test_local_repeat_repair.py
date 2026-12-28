import json
import unittest

from online_study.learning import Controller, Representation
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.local_repeat_repair import ARMS, compile_program, restriction, select
from wide_transfer.repair_stress import CHALLENGE_ROUNDS, ORDINARY_ROUNDS


class LocalRepeatRepairTest(unittest.TestCase):
    def setUp(self):
        self.reference = DeadlineController(Controller(Representation(), 0, {(reading,): (1,) * 12 for reading in (1, 2)}))
        self.repair = ((0, 2, ((2, 3),)), (3, 2, ()))
        self.program = self.repair, (0, 3, (2,))

    def test_only_the_unverified_repeat_is_replaced(self):
        policy = compile_program(self.reference, self.program)
        for reading, first, late in ((1, 2, 1), (2, 3, 2)):
            context = policy.representation.start(reading)
            self.assertEqual(policy.action(context, 12), first)
            for remaining in (12, 11, 10):
                actual = policy.action(context, remaining)
                context = policy.representation.advance(context, actual, reading)
            self.assertEqual(policy.action(context, 9), late)
            self.assertEqual(policy.action(context, 9, True), policy.fallback)

    def test_history_follows_the_executed_command(self):
        policy = compile_program(self.reference, self.program)
        context = policy.representation.start(1)
        for actual in (1, 1, 1):
            context = policy.representation.advance(context, actual, 1)
        self.assertEqual(policy.action(context, 9), 2)

    def test_whole_rejection_and_local_recourse_use_the_same_new_trials(self):
        control = ((0, 3, ()), (3, 3, ()))
        metadata = dict(available=tuple((age, command) for age in (0, 2, 3) for command in (1, 2, 3)),
                        base_options=1, global_assay=dict(control=control, supported=True),
                        secondary=None, reference_mean=.3, bank=(dict(plan=self.repair, mean=.72, challenge_min=.4),))
        self.assertEqual(restriction(metadata, .3), self.program)
        evidence = dict(program=self.program, ordinary=[.55] * ORDINARY_ROUNDS, challenge=[.45] * CHALLENGE_ROUNDS)
        self.assertIsNone(select(metadata, evidence, ARMS[0], .3))
        self.assertEqual(select(metadata, evidence, ARMS[1], .3), self.program)
        recorded = json.loads(json.dumps(evidence))
        self.assertEqual(select(json.loads(json.dumps(metadata)), recorded, ARMS[1], .3), recorded['program'])
        evidence['challenge'][-1] = .1
        self.assertIsNone(select(metadata, evidence, ARMS[1], .3))
