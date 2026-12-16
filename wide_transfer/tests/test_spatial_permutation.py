import unittest

import numpy as np

from wide_transfer.spatial_permutation import fit_permutation, perfect_matching


class SpatialPermutationTests(unittest.TestCase):
    def test_only_edges_in_a_complete_permutation_can_affect_prediction(self):
        graph = np.array(((1, 1, 1, 0), (1, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)), dtype=bool)
        fitted = perfect_matching(graph)
        self.assertIsNotNone(fitted)
        self.assertFalse(fitted.allowed[0, 2])
        observations = np.array(((1, 1, 2, 3), (0, 1, 2, 3)))
        predicted, identifiable = fitted.predict(observations)
        np.testing.assert_array_equal(predicted[0], observations[0])
        np.testing.assert_array_equal(identifiable, (True, False))

    def test_an_independent_transition_falsifies_the_permutation(self):
        observation = np.arange(4)
        ordinary = [(observation, observation)] * 3
        changed = [(observation, observation[::-1])] * 3
        fitted, status = fit_permutation(ordinary, ordinary, len(observation))
        self.assertEqual(status, "compatible")
        self.assertTrue(fitted.identified)
        self.assertEqual(fit_permutation(ordinary, changed, len(observation)), (None, "contradicted_check"))
