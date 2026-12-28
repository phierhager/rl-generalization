import unittest
from collections import defaultdict

import numpy as np

from online_study.learning import Controller, Representation
from online_study.worlds import Outcome
from wide_transfer.envelope_learner import DeadlineController, EnvelopeInterface
from wide_transfer.spatial_controller import SpatialController
from wide_transfer.spatial_goal import SpatialToken
from wide_transfer.spatial_hypotheses import fit_action
from wide_transfer.spatial_search import StructuredSearch
from wide_transfer.stochastic_renewal import paired_repair, validated_mappings
from wide_transfer.transport_learner import CheckedTrials


class ReassignedMove:
    interface = EnvelopeInterface(4, 0, (0, 1, 2), (0, 1, 2), fixed_retreat=.25,
                                  early_exit_floor=1.0, terminal_rewards_only=True)

    def __init__(self):
        self.spent = 0
        self.start = SpatialToken(1, [[4, 1]])
        self.goal = SpatialToken(2, [[1, 4]])

    def reset(self):
        self.spent += 1
        return self.start

    def step(self, action):
        self.spent += 1
        if action == 0:
            return action, Outcome(self.start, .25, 0, True)
        if action == 1:
            return action, Outcome(self.start, 0.0, 0, False)
        return action, Outcome(self.goal, 1.0, 0, True)

    def truncate(self):
        pass


class StochasticRenewalTests(unittest.TestCase):
    def test_remap_requires_agreement_between_probe_folds(self):
        board = np.array((0, 1, 2), dtype=np.uint64)
        alternate = board[::-1]
        still, reverse = [(board, board)] * 4, [(board, alternate)] * 4
        effects = {1: fit_action(still, still, (1, 3)), 2: fit_action(reverse, reverse, (1, 3))}
        first = defaultdict(list, {1: reverse, 2: still})
        wrong = defaultdict(list, {1: still, 2: reverse})
        fitted = validated_mappings((first, first), effects, (1, 2))
        self.assertEqual(set(fitted), {1, 2})
        self.assertIs(fitted[1].nominal, effects[2])
        self.assertEqual(validated_mappings((first, wrong), effects, (1, 2)), {})

    def test_paired_repair_counts_incumbent_retreat_after_an_alarm(self):
        world = ReassignedMove()
        initial, goal = world.start.view[0].ravel(), world.goal.view[0].ravel()
        examples = [(initial, goal), (goal, initial), (initial, goal)]
        effect = fit_action(examples, examples, (1, 2))
        old = DeadlineController(SpatialController(StructuredSearch({1: effect}, (1, 2), [goal]), 4, 0, .25))
        new = DeadlineController(Controller(Representation(), 0, {(world.start,): (2,) * 4}))
        self.assertTrue(paired_repair(CheckedTrials(world), new, old, 400, 1))


if __name__ == "__main__":
    unittest.main()
