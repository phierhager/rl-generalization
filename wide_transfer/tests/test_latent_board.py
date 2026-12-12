from collections import Counter
import json
import unittest

import numpy as np

from wide_transfer.latent_board import Belief, ExpectedBelief, LatentController, distances_to_visibility, restore
from wide_transfer.spatial_goal import SpatialToken
from wide_transfer.spatial_hypotheses import Agreement
from wide_transfer.spatial_permutation import Permutation
from wide_transfer.spatial_search import StructuredSearch


class LatentBoardTests(unittest.TestCase):
    def test_inventory_leaves_ambiguous_cells_open_until_a_move_reveals_one(self):
        counts = Counter({1: 2, 2: 1, 3: 1})
        first = Belief.empty(counts).measure(np.array((99, 3, 1, 99), dtype=np.uint64))
        self.assertEqual(first.known.tolist(), [False, True, True, False])
        predicted = first.shift(np.array((1, 2, 3, 0)))
        restored = predicted.measure(np.array((99, 1, 2, 99), dtype=np.uint64))
        self.assertTrue(restored.known.all())
        np.testing.assert_array_equal(restored.labels, (3, 1, 2, 1))
        self.assertIsNone(predicted.measure(np.array((99, 2, 2, 99), dtype=np.uint64)))

    def test_direct_visibility_requires_a_path_through_checked_moves(self):
        visible = np.array((True, False, False, False))
        order = np.array((1, 2, 0, 3))
        np.testing.assert_array_equal(distances_to_visibility(visible, (order,)), (0, 1, 2, -1))

    def test_controller_probes_only_when_a_checked_action_reveals_cells(self):
        initial = SpatialToken(1, [[99, 3, 1, 99]])
        complete = SpatialToken(2, [[1, 3, 1, 2]])
        after = SpatialToken(3, [[99, 1, 2, 99]])
        wrong = SpatialToken(4, [[99, 2, 2, 99]])
        counts = Counter(map(int, complete.view[0].ravel()))
        indices = np.array((1, 2, 3, 0))
        model = Agreement((Permutation(indices, np.eye(4, dtype=bool)[indices]),))
        search = StructuredSearch({1: model}, (1, 4), [])
        policy = LatentController(search, counts, 6, 0, .25, 4)
        self.assertEqual(policy.action((initial,), 6), 1)
        projection = policy.guards[(initial,), 1]
        self.assertIsInstance(projection[0], ExpectedBelief)
        self.assertEqual(projection, (after, 0.0, 0))
        self.assertNotEqual(projection, (wrong, 0.0, 0))
        policy.action((after,), 5)
        self.assertEqual(policy.complete_later, 1)
        persisted = restore(json.loads(json.dumps(policy.record())), 6)
        self.assertEqual(policy.record(), persisted.record())
        self.assertEqual(persisted.action((initial,), 6), 1)
        no_probes = LatentController(search, counts, 6, 0, .25, 0)
        self.assertEqual(no_probes.action((initial,), 6), 0)


if __name__ == "__main__":
    unittest.main()
