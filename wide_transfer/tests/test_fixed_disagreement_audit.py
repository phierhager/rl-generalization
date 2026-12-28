from random import Random
import unittest

from online_study.learning import Controller, Representation
from online_study.worlds import Outcome
from wide_transfer.envelope_learner import EnvelopeInterface
from wide_transfer.fixed_disagreement_audit import collect


class ProtectedWorld:
    def __init__(self):
        self.interface = EnvelopeInterface(3, 0, (0, 1), (0, 1), 0, (), fixed_retreat=.5,
                                           early_exit_floor=.5, terminal_rewards_only=True)
        self.spent = self.blocked = 0
        self.random = Random("paired reset draw")

    def reset(self):
        self.spent += 1
        return self.random.getrandbits(1)

    def step(self, action):
        self.spent += 1
        return action, Outcome(0, 1. if action else .5, 0, True)

    def truncate(self):
        pass


class FixedDisagreementAuditTests(unittest.TestCase):
    def test_records_only_real_disagreements_from_both_complete_arms(self):
        representation = Representation()
        reference = Controller(representation, 0)
        candidate = Controller(representation, 0, {(1,): (1, 1, 1)})
        world = ProtectedWorld()
        audit = collect(world, reference, candidate, 160, 640, "assignment", .5)
        randomized, resets = Random("assignment"), Random("paired reset draw")
        arms = [0, 0]
        for _ in range(160):
            branch = randomized.getrandbits(1)
            arms[branch] += resets.getrandbits(1)
        self.assertEqual(audit.candidate_returns, (1.,) * arms[1])
        self.assertEqual(audit.reference_returns, (.5,) * arms[0])
        self.assertEqual(world.spent, 320)

    def test_refuses_when_protection_or_budget_is_unavailable(self):
        reference = Controller(Representation(), 0)
        world = ProtectedWorld()
        self.assertIsNone(collect(world, reference, reference, 100, 400, "assignment", None))
        self.assertIsNone(collect(world, reference, reference, 100, 399, "assignment", .5))
        self.assertEqual(world.spent, 0)
