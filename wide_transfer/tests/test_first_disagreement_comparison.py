import unittest
from types import SimpleNamespace

import numpy as np

from wide_transfer import first_disagreement_comparison as study


class Actor:
    guards = {}

    def __init__(self, command):
        self.command = command
        self.representation = self

    def start(self, observation):
        return observation

    def advance(self, _state, _action, observation):
        return observation

    def action(self, state, _remaining):
        return self.command if state == 20 else 'wait'


def recorded(command, later_observation):
    return SimpleNamespace(observation=10, trace=(
        (3, 'wait', SimpleNamespace(observation=20)),
        (2, command, SimpleNamespace(observation=later_observation)),
    ))


class FirstDisagreementTest(unittest.TestCase):
    def test_boundary_excludes_the_action_and_following_observation(self):
        public = study.model.PublicFeatures({10: 0, 20: 1, 70: 2, 80: 3})
        actors = (Actor('a'), Actor('b'))
        before_a = study.first_disagreement(recorded('a', 70), actors, public, 0)
        before_b = study.first_disagreement(recorded('b', 80), actors, public, 1)
        self.assertEqual((before_a[0], before_b[0]), (1, 1))
        np.testing.assert_array_equal(before_a[1], before_b[1])
        self.assertIsNone(study.first_disagreement(recorded('a', 70), (actors[0], actors[0]), public, 0))


    def test_earlier_resets_can_adjust_the_score_without_changing_its_expectation(self):
        low, high = np.array([.2]), np.array([.8])
        earlier = [(1, .5, (0, low)), (0, .25, (1, low)), (1, 1., None), (0, .8, (1, high)), (1, .9, (2, high))]
        compared_a = study.comparison_scores([*earlier, (0, .25, (1, high))], .7)
        compared_b = study.comparison_scores([*earlier, (1, .75, (1, high))], .7)
        np.testing.assert_array_equal(compared_a[:-1], compared_b[:-1])
        np.testing.assert_array_equal(compared_a[2, 1:], [0., 0.])
        self.assertNotEqual(compared_b[-1, 1], compared_b[-1, 2])
        np.testing.assert_allclose((compared_a[-1] + compared_b[-1]) / 2, [.5, .5, .5])
