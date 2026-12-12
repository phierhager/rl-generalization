"""Check command relabeling from partial controlled movements."""

import unittest
from itertools import product

import numpy as np

from wide_transfer.raster_effects import Raster
from wide_transfer.raster_transport import common_move, identify_commands, next_motion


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

        incomplete = Raster(original.axes, original.shape, original.offset, original.free, original.commands[:-1])
        self.assertEqual(identify_commands(incomplete, before, after, commands, fold, actions), (translated, True))

        after[1] = (1, 0, 0, 0)
        after[5] = (1, 0, 0, 0)
        confirmation, compatible = identify_commands(original, before, after, commands, fold, actions)
        self.assertTrue(compatible)
        self.assertLess(len(confirmation), len(actions))

        after[1] = (-1, 0, 0, 0)
        self.assertEqual(identify_commands(original, before, after, commands, fold, actions), ((), False))

    def test_alternate_joint_moves_reach_a_missing_direct_step(self):
        motion = (((-1, 0), (0, -1)), ((0, 1), (0, 1)), ((1, 0), (0, -1)))
        layout = Raster((0, 1, 2, 3), (3, 3), 0, (0.,), tuple(enumerate(motion)))
        occupied = np.asarray(((1, 1), (1, 2)))
        command, following = next_motion(layout, np.ones(9, dtype=bool), occupied, np.asarray(motion), (1, 2), 3)
        self.assertEqual(command, 0)
        np.testing.assert_array_equal(following, ((0, 1), (1, 1)))

    def test_ambiguous_meaning_can_have_identified_progress(self):
        meanings = (((0, 1), (0, -1)), ((0, 1), (1, 0)))
        layout = Raster((0, 1, 2, 3), (3, 3), 0, (0.,), (), ((4, meanings),))
        occupied = np.asarray(((1, 1), (1, 2)))
        cells = np.ones(9, dtype=bool)
        self.assertEqual(common_move(layout, cells, occupied, (1, 2)), 4)
        cells[8] = False
        self.assertIsNone(common_move(layout, cells, occupied, (1, 2)))
        self.assertIsNone(common_move(layout, np.ones(9, dtype=bool), occupied, (2, 1)))
