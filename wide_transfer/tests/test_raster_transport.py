"""Check command relabeling from partial controlled movements."""

import unittest
from itertools import product

import numpy as np

from wide_transfer.raster_effects import Raster
from wide_transfer.raster_transport import identify_commands


class RasterTransportTests(unittest.TestCase):
    def test_partial_movements_identify_joint_relabeling(self):
        moves = tuple(product(((-1, 0), (1, 0)), ((0, -1), (0, 1))))
        actions = tuple(range(len(moves)))
        original = Raster((0, 1, 2, 3), (3, 3), 0, (0.,), tuple(enumerate(moves)))
        labels = (2, 0, 3, 1)
        rows = []
        for action, meaning in enumerate(labels):
            left, right = moves[meaning]
            rows.extend(((*left, 0, 0), (0, 0, *right)))
        before = np.zeros_like(rows)
        after = np.asarray(rows)
        commands = np.repeat(actions, 2)
        fold = np.tile((0, 1), len(actions))
        translated, compatible = identify_commands(original, before, after, commands, fold, actions)
        self.assertTrue(compatible)
        self.assertEqual(translated, tuple((action, moves[meaning]) for action, meaning in enumerate(labels)))

        after[1] = (1, 0, 0, 0)
        after[5] = (1, 0, 0, 0)
        confirmation, compatible = identify_commands(original, before, after, commands, fold, actions)
        self.assertTrue(compatible)
        self.assertLess(len(confirmation), len(actions))

        after[1] = (-1, 0, 0, 0)
        self.assertEqual(identify_commands(original, before, after, commands, fold, actions), ((), False))
