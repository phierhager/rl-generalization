import json
import unittest

import numpy as np

from online_study.worlds import Outcome
from wide_transfer.core import episode
from wide_transfer.envelope_learner import DeadlineController, EnvelopeInterface
from wide_transfer.spatial_controller import SpatialController, restore
from wide_transfer.spatial_fit import episode_evidence
from wide_transfer.spatial_goal import SpatialToken
from wide_transfer.spatial_hypotheses import fit_action
from wide_transfer.spatial_search import StructuredSearch


def pair(before, after):
    return np.asarray(before, dtype=np.uint64), np.asarray(after, dtype=np.uint64)


class OneMove:
    interface = EnvelopeInterface(4, 0, (0, 1), (0, 1), fixed_retreat=0.25, early_exit_floor=0.25,
                                  terminal_rewards_only=True)

    def __init__(self, fails=False, changed_goal=False):
        self.spent = 0
        self.fails, self.changed_goal = fails, changed_goal
        self.initial = SpatialToken(1, [[4, 1]])
        self.goal = SpatialToken(2, [[1, 4]])
        self.commands = []

    def reset(self):
        self.spent += 1
        return self.initial

    def step(self, action):
        self.commands.append(action)
        self.spent += 1
        if action == 0:
            return action, Outcome(self.initial, 0.25, 0, True)
        if self.fails:
            return action, Outcome(self.initial, 0.0, 0, False)
        return action, Outcome(self.goal, 0.0 if self.changed_goal else 1.0, 0, not self.changed_goal)

    def truncate(self):
        pass


class SpatialControllerTests(unittest.TestCase):
    def test_marker_swap_composes_only_for_checked_destination_types(self):
        examples = [pair((9, 1, 2), (1, 9, 2)), pair((1, 9, 2), (1, 2, 9)), pair((1, 2, 9), (1, 2, 9))]
        model = fit_action(examples, list(reversed(examples)), (1, 3))
        self.assertIsNotNone(model)
        start = np.asarray((2, 9, 1), dtype=np.uint64)
        predicted, identifiable = model.predict(start)
        self.assertTrue(identifiable)
        np.testing.assert_array_equal(predicted, (2, 1, 9))
        self.assertFalse(model.predict(np.asarray((2, 9, 3), dtype=np.uint64))[1])
        contradicted = examples + [pair((1, 9, 2), (9, 1, 2))]
        self.assertIsNone(fit_action(examples, contradicted, (1, 3)))

    def test_roundtrip_rollout_distinguishes_motion_and_goal_departures(self):
        world = OneMove()
        initial, target = world.initial.view[0].ravel(), world.goal.view[0].ravel()
        transitions = [(initial, target), (target, initial), (initial, target)]
        effect = fit_action(transitions, transitions[::-1], (1, 2))
        candidate = DeadlineController(SpatialController(StructuredSearch({1: effect}, (1, 2), [target]), 4, 0, .25))
        record = json.loads(json.dumps(candidate.record()))
        restored = restore(record, 4)
        result = episode(world, 10, restored)
        self.assertEqual((result.returned, result.alarm), (1.0, None))
        self.assertEqual(world.commands, [1])
        for failures, expected_alarm in [({"fails": True}, (2, False)), ({"changed_goal": True}, (2, True))]:
            changed = OneMove(**failures)
            result = episode(changed, 10, restored)
            self.assertEqual((result.returned, result.alarm), (0.25, expected_alarm))
            self.assertEqual(changed.commands, [1, 0])

    def test_repeated_rows_do_not_count_as_independent_episodes(self):
        world = OneMove(fails=True)
        initial = world.initial.view[0].ravel()
        target = world.goal.view[0].ravel()
        examples = [(initial, target), (target, initial), (initial, target)]
        model = fit_action(examples, examples, (1, 2))
        reference = SpatialController(StructuredSearch({1: model}, (1, 2), [target]), 4, 0, .25)
        trial = episode(world, 10, reference)
        repeated = trial.__class__(trial.start, trial.observation, trial.trace * 10, trial.returned, trial.alarm)
        self.assertEqual(episode_evidence([repeated, repeated], (1, 2), (1,), {}), {})


if __name__ == "__main__":
    unittest.main()
