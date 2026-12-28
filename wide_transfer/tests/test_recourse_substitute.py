import unittest

from online_study.learning import Controller, Representation
from wide_transfer.compose_decisions_transfer import controller
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.recourse_substitute import ARMS, SubstituteRecourse, alternatives, best_substitute, compile_program, select


class RecourseSubstituteTest(unittest.TestCase):
    def setUp(self):
        self.reference = DeadlineController(Controller(Representation(), 0, {(1,): (1,) * 12, (2,): (1,) * 12}))
        self.plan = ((0, 2, ((2, 3),)), (3, 2, ()))
        self.restriction = (0, 3, (2,))
        self.program = self.plan, self.restriction

    def end_of_prefix(self, policy, reading):
        context = policy.representation.start(reading)
        for remaining in (12, 11, 10):
            command = policy.action(context, remaining)
            self.assertEqual(command, 1 if remaining < 12 else (2 if reading == 1 else 3))
            context = policy.representation.advance(context, command, reading)
        return context

    def test_substitute_changes_only_the_actual_recurring_branch(self):
        ordinary = compile_program(self.reference, self.program)
        candidate = compile_program(self.reference, (self.plan, (*self.restriction, 3)))
        for reading in (1, 2):
            self.assertEqual(ordinary.action(self.end_of_prefix(ordinary, reading), 9), reading)
            self.assertEqual(candidate.action(self.end_of_prefix(candidate, reading), 9), 3 if reading == 1 else 2)
        screening = DeadlineController(SubstituteRecourse(self.reference, controller(self.reference, self.plan),
                                                          self.restriction, 3, True))
        self.assertEqual(screening.action(self.end_of_prefix(screening, 2), 9), self.reference.fallback)

    def test_eligible_commands_and_fresh_risk_screen(self):
        available = tuple((time, action) for time in (0, 1, 3) for action in (1, 2, 3, 4))
        self.assertEqual(alternatives(self.program, available), (1, 3, 4))
        returns = ((.35, .37, .38), (.36, .37, .4), (.42, .5, .6), (.2, .82, .84))
        result = best_substitute(returns, .3)
        self.assertEqual(result, 1)
        evidence = dict(commands=(1, 3, 4), selected=result, challenged=[.55] * 6)
        self.assertEqual(select(self.program, evidence, ARMS[0], .3), self.program)
        self.assertEqual(select(self.program, evidence, ARMS[1], .3), (self.plan, (*self.restriction, 3)))
        evidence['challenged'][0] = .29
        self.assertEqual(select(self.program, evidence, ARMS[1], .3), self.program)
