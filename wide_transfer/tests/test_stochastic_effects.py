from collections import defaultdict
from random import Random
import unittest

import numpy as np

from wide_transfer.spatial_goal import SpatialToken
from wide_transfer.stochastic_controller import ResponsePolicy, ResponseSignature, restore
from wide_transfer.stochastic_effects import calibrate_responses, checked_responses
from wide_transfer.stochastic_landmarks import checked_conditional_responses
from wide_transfer.spatial_search import StructuredSearch


class StochasticEffectsTests(unittest.TestCase):
    def example(self, seed, outside=False):
        rng = Random(seed)
        permutations = ((1, 0, 2), (0, 2, 1))
        evidence = defaultdict(list)
        for action in (0, 1):
            for i in range(64):
                before = np.array(rng.sample(range(3), 3), dtype=np.uint64)
                after = before[list(permutations[action if i < 53 else 1 - action])]
                if outside and i >= 44:
                    after = np.array((0, 0, 0), dtype=np.uint64)
                evidence[action].append((before, after))
        return evidence

    def test_held_back_effect_mixture_allows_known_slips_only(self):
        first, second = self.example(0), self.example(1)
        check = self.example(2)
        verified = checked_responses(first, second, check, (0, 1))
        self.assertEqual(set(verified), {0, 1})
        token = np.array((0, 1, 2), dtype=np.uint64)
        predicted, valid = verified[0].predict(token)
        self.assertTrue(valid)
        np.testing.assert_array_equal(predicted, (1, 0, 2))
        self.assertEqual({tuple(board) for board in verified[0].successors(token)}, {(1, 0, 2), (0, 2, 1)})
        self.assertEqual(checked_responses(first, second, self.example(3, outside=True), (0, 1)), {})
        basis = {action: response.nominal for action, response in verified.items()}
        self.assertEqual(calibrate_responses(basis, check, 2, attempts=100), {})

    def test_goal_obligation_is_evaluated_on_realized_response(self):
        goal = SpatialToken(1, [[1, 2, 3]])
        slip = SpatialToken(2, [[1, 3, 2]])
        other = SpatialToken(3, [[2, 1, 3]])
        goal_board, slip_board = (token.view[0].ravel() for token in (goal, slip))
        expect = ResponseSignature((goal_board, slip_board), (1, 3), (goal_board,), 0.25)
        self.assertEqual(expect, (slip, 0, 0))
        self.assertEqual(expect, (goal, 1, 0))
        self.assertNotEqual(expect, (goal, 0, 0))
        self.assertEqual(expect[0], goal)
        self.assertNotEqual(expect, (other, 0, 0))
        self.assertNotEqual(expect[0], other)

    def test_slips_among_state_conditional_effects_are_identified(self):
        rng = Random(23)
        folds = [defaultdict(list) for _ in range(3)]
        for fold in folds:
            for action in (0, 1):
                for _ in range(360):
                    before = np.array(rng.sample(range(9), 9), dtype=np.uint64)
                    realized = action if rng.random() > .15 else 1 - action
                    blank = int(np.flatnonzero(before == 0)[0])
                    x, y = divmod(blank, 3)
                    destination = blank + (1 if realized == 0 else 3)
                    after = before.copy()
                    if (y if realized == 0 else x) < 2:
                        after[blank], after[destination] = before[destination], before[blank]
                    fold[action].append((before, after))
        self.assertEqual(checked_responses(*folds, (0, 1)), {})
        calibrated = checked_conditional_responses(*folds, (0, 1), (3, 3))
        self.assertEqual(set(calibrated), {0, 1})
        board = np.array((2, 1, 3, 4, 0, 5, 6, 8, 7), dtype=np.uint64)
        result, identified = calibrated[0].predict(board)
        self.assertTrue(identified)
        np.testing.assert_array_equal(result, (2, 1, 3, 4, 5, 0, 6, 8, 7))
        self.assertEqual(len(calibrated[0].successors(board)), 2)
        controller = ResponsePolicy(StructuredSearch(calibrated, (3, 3), [result]), 6, 127, 0.25)
        restored = restore(controller.record(), 6)
        self.assertEqual(controller.record(), restored.record())
        np.testing.assert_array_equal(restored.search.models[0].predict(board)[0], result)


if __name__ == "__main__":
    unittest.main()
