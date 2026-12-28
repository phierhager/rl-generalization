"""The model must check a destination before a visit writes its new value."""

import unittest
from itertools import product

import numpy as np

from wide_transfer.raster_effects import UNIT, choose_raster


class RasterEffectTests(unittest.TestCase):
    def test_successful_entries_reveal_pre_entry_labels(self):
        samples = []
        obstacle = (1, 1)
        points = [(row, column) for row, column in product(range(3), repeat=2) if (row, column) != obstacle]
        for fold, _ in product(range(3), range(12)):
            for row, column in points:
                for action, (dr, dc) in enumerate(UNIT):
                    start = np.zeros((3, 3))
                    start[obstacle] = 2
                    start[row, column] = 1
                    target = row + dr, column + dc
                    viable = target in points
                    following = start.copy()
                    if viable:
                        following[target] = 1
                    samples.append((np.r_[start.ravel(), row, column],
                                    np.r_[following.ravel(), *(target if viable else (row, column))],
                                    action, viable, fold))
        data = tuple(np.asarray(part) for part in zip(*samples, strict=True))
        for use_terminal in (False, True):
            with self.subTest(use_terminal=use_terminal):
                model = choose_raster(*data, use_terminal=use_terminal)
                self.assertIsNotNone(model)
                self.assertEqual(model.shape, (3, 3))
                self.assertEqual(model.free, (0., 1.))
                self.assertEqual(model.axes, (9, 10))
                self.assertEqual(model.commands, tuple((index, (move,)) for index, move in enumerate(UNIT)))
