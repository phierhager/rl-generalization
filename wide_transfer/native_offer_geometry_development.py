"""Compare opaque and geometric readouts of disclosed native line offers."""

import argparse
from collections import defaultdict
from pathlib import Path
from random import Random
import re

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.action_geometry_development import ridge
from wide_transfer.structure_transport_external_tasks import line_catalogue, morpion_position


SPLITS = range(64)
TRAINING_BOARDS = (4, 8, 16, 32)
TEST_BOARDS = 16
AXES = ((1, 0), (0, 1), (1, 1), (1, -1))


def geometry(board, points):
    empty, = np.flatnonzero(board[tuple(points.T)] == 0)
    vertex = points[empty]
    padded = np.pad(board, 3)
    x, y = vertex + 3
    context = padded[x - 3:x + 4, y - 3:y + 4]
    line = points[1] - points[0]
    occupancy = [np.sum(context[3 - radius:4 + radius, 3 - radius:4 + radius]) for radius in (1, 2, 3)]
    # Segment counts use only the displayed occupied vertices and proposed placement.
    segments = np.zeros((2, 4))
    for axis in map(np.asarray, AXES):
        along_line = int(np.array_equal(axis, line) or np.array_equal(axis, -line))
        for start in range(-3, 1):
            run = vertex + np.arange(start, start + 4)[:, None] * axis
            if np.all((run >= 0) & (run < len(board))):
                segments[along_line, board[tuple(run.T)].sum()] += 1
    return np.r_[vertex, points[0], line, empty, occupancy, segments.ravel(), context.ravel()]


def catalogue():
    offers = defaultdict(list)
    for prefix, actions, outcomes in line_catalogue():
        state = morpion_position(prefix)
        displayed = str(state)
        board = np.asarray([list(map(int, row)) for row in displayed.splitlines()])
        coordinates = (re.findall(r'\[(\d+),(\d+)\]', state.action_to_string(command)) for command in actions)
        left, right = (geometry(board, np.asarray(points, dtype=int)) for points in coordinates)
        target = np.asarray(outcomes[0]) - outcomes[1]
        offers[displayed].append((left - right, target))
    return offers


def examples(boards, offers):
    features, targets = zip(*(entry for board in boards for entry in offers[board]), strict=True)
    return np.asarray(features), np.asarray(targets)


def cases():
    offers = catalogue()
    keys = sorted(offers)
    if len(keys) < max(TRAINING_BOARDS) + TEST_BOARDS:
        raise ValueError('need enough distinct native layouts for disjoint splits')
    for split in SPLITS:
        shuffled = Random(f'native-offer-geometry-development:{split}').sample(keys, len(keys))
        test, actual = examples(shuffled[-TEST_BOARDS:], offers)
        for size in TRAINING_BOARDS:
            train, labels = examples(shuffled[:size], offers)
            mu, deviation = train.mean(axis=0), train.std(axis=0).clip(min=.1)
            normalized = (train - mu) / deviation
            average = labels.mean(axis=0)
            weights = ridge(normalized, labels - average, 8.)
            estimate = ((test - mu) / deviation) @ weights + average
            for metric, values, predictions, constant in zip(
                    ('terminal_score', 'immediate_options'), actual.T, estimate.T, average, strict=True):
                yield dict(split=split, training_boards=size, training_pairs=len(labels), test_boards=TEST_BOARDS,
                           test_pairs=len(actual), objective=metric,
                           opaque_correct=int(np.count_nonzero((values > 0) == (constant > 0))),
                           geometry_correct=int(np.count_nonzero((values > 0) == (predictions > 0))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.output, list(cases()))
