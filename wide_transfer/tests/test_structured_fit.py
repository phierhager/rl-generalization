import json
import unittest

import numpy as np

from online_study.worlds import Outcome
from wide_transfer.core import Trial
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.improvement_learner import run as continual_run
from wide_transfer.spatial_goal import SpatialToken
from wide_transfer.structured_decisions import run
from wide_transfer.structured_fit import StructuredFit, restore
from wide_transfer.tests.test_improvement_learner import SCHEDULE, TwoActions
from wide_transfer.transport_learner import used_actions


class StructuredFitTests(unittest.TestCase):
    def test_raw_arm_matches_the_sealed_continual_learner(self):
        for broken in (False, True):
            expected = continual_run(TwoActions(broken), "raw-comparator", 1500, SCHEDULE)
            actual = run(TwoActions(broken), "raw-comparator", 1500, SCHEDULE)
            self.assertEqual(expected, actual)

    def test_projected_policy_reuses_a_goal_view_after_serialization(self):
        interface = TwoActions.interface
        empty = np.zeros((3, 3), dtype=int)
        reached = empty.copy()
        reached[1, 2] = 4
        model = StructuredFit(interface, "structured-fixture", 0.25)
        for i in range(12):
            start = SpatialToken(10 + i, empty, instruction="find marked tile")
            final = SpatialToken(100 + i, reached, instruction="find marked tile")
            model.learn(Trial(i, start, [(5, 0, Outcome(final, 1.0, 0, True))], 1.0, None))
        proposal = DeadlineController(model.bank()["goal_view"])
        record = json.loads(json.dumps(proposal.record()))
        restored = restore(record, interface.horizon)
        self.assertIn(0, used_actions(record))
        new_start = SpatialToken(201, empty, instruction="find marked tile")
        self.assertEqual(restored.action(restored.representation.start(new_start), 5), 0)
        self.assertEqual(restored.action(restored.representation.start(202), 5), 127)
        changed_shape = SpatialToken(203, np.zeros((2, 2), dtype=int))
        self.assertEqual(restored.action(restored.representation.start(changed_shape), 5), 127)
        self.assertEqual(restored.action(restored.representation.start(new_start), 1), 127)
