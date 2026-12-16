"""Isolate information gained by placing a concealed native puzzle piece."""

import argparse
from functools import cache
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.certified_feedback_switch_study import WITNESS_DRAWS
from wide_transfer.panel import FALLBACK
from wide_transfer.structural_portfolio_flatpack import BLOCKS, GRID, PLACEMENTS, POSITION_COUNT
from wide_transfer.structural_portfolio_panel import FAMILIES, NativeEpisodes, lock
from wide_transfer.transport_learner import CheckedTrials


FULL = (1 << (GRID * GRID)) - 1
HIDDEN = BLOCKS - 1
EDGES = tuple(product(range(GRID - 2), repeat=2))


def footprint(shape, row, column):
    return sum(1 << ((row + i) * GRID + column + j) for i, j in zip(*np.nonzero(shape), strict=True))


POSITION_MASK = tuple(footprint(np.ones((3, 3), dtype=bool), row, column) for row, column in EDGES)


@cache
def visible_completions(pieces):
    shapes = np.asarray(pieces).reshape(HIDDEN, 3, 3)
    candidates = [[] for _ in range(HIDDEN)]
    for index, (piece, rotation, row, column) in enumerate(PLACEMENTS):
        if piece >= HIDDEN:
            continue
        covered = footprint(np.rot90(shapes[piece], -rotation), row, column)
        candidates[piece].append((covered, index))
    remainders = {}

    def arrange(covered, used):
        if len(used) == HIDDEN:
            remainders.setdefault(FULL ^ covered, used)
            return
        for mask, placement in candidates[len(used)]:
            if mask & covered == 0:
                arrange(covered | mask, (*used, placement))

    arrange(0, ())
    return remainders


def public_position(remainders):
    return max(range(POSITION_COUNT), key=lambda pos: sum(rest & ~POSITION_MASK[pos] == 0 for rest in remainders))


def orientation_oracle(remainders, piece):
    rotations = tuple(np.rot90(piece, -rotation) for rotation in range(4))
    optimistic = tuple(sum(footprint(shape, row, column) in remainders for shape in rotations) for row, column in EDGES)
    best = max(range(POSITION_COUNT), key=optimistic.__getitem__)
    return best, optimistic[best] / len(rotations)


def place(world, index):
    selected, position = divmod(index, POSITION_COUNT)
    _, pending = world.step(selected)
    if pending.done:
        raise ValueError("the geometry witness could not select its next piece")
    _, finished = world.step(position)
    return finished


def replay(world, task, remainders, position):
    outcome = place(world, HIDDEN * 4 * POSITION_COUNT + position)
    if outcome.done:
        return outcome.reward
    grid = np.asarray(task.state.grid != 0).ravel()
    observed = sum(1 << index for index, occupied in enumerate(grid) if occupied)
    for index in remainders.get(observed, ()):
        outcome = place(world, index)
        if outcome.done:
            return outcome.reward
    _, outcome = world.step(FALLBACK)
    return outcome.reward


def study(output):
    seal = lock()
    family, regime = "flat_pack", "observation"
    floor = FAMILIES[family].baseline
    rows = []
    for draw in WITNESS_DRAWS:
        seed = f"structural-native-witness:{family}:{draw}"
        environment = NativeEpisodes(family, regime, 0, seed)
        try:
            world = CheckedTrials(environment)
            world.reset()
            task = environment.task
            visible = tuple(tuple(block.ravel()) for block in np.asarray(task.state.blocks[:HIDDEN] != 0))
            remainders = visible_completions(visible)
            position = public_position(remainders)
            hidden = np.asarray(task.state.blocks[HIDDEN] != 0)
            best, scale = orientation_oracle(remainders, hidden)
            known = bool(scale)
            received = replay(world, task, remainders, position)
            if environment.blocked or received not in (floor, 1.) or (received > floor and not known):
                raise ValueError("the public placement replay violated the protected payout or oracle support")
        finally:
            environment.close()
        comparator = NativeEpisodes(family, regime, 0, seed)
        try:
            world = CheckedTrials(comparator)
            world.reset()
            paid = replay(world, comparator.task, remainders, best)
            predicted = floor + (1 - floor) * (footprint(hidden, *EDGES[best]) in remainders)
            if comparator.blocked or paid != predicted:
                raise ValueError("the orientation oracle disagreed with the native footprint")
        finally:
            comparator.close()
        rows.append(dict(family=family, regime=regime, draw=draw, lock=seal, full_information=1. if known else floor,
                         orientation_upper=floor + (1 - floor) * scale, orientation_replay=paid, public_replay=received,
                         placements=len(remainders), public_position=position, oracle_position=best))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    fields = ("full_information", "orientation_upper", "orientation_replay", "public_replay")
    write_csv(output / "orientation.csv", [dict(family=family, regime=regime, draws=len(rows), lock=seal,
                                               **{field: mean(row[field] for row in rows) for field in fields})])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    study(**vars(parser.parse_args()))
