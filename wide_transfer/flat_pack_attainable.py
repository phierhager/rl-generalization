"""Independently compute the attainable payout conditional on a native FlatPack board."""

import argparse
from functools import cache
from math import comb
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.certified_feedback_switch_study import WITNESS_DRAWS
from wide_transfer.panel import FALLBACK, REGIMES
from wide_transfer.structural_portfolio_flatpack import BLOCKS, COMMANDS, GRID, HORIZON, PLACEMENTS, POSITION_COUNT, REMAP
from wide_transfer.structural_portfolio_panel import FAMILIES, NativeEpisodes, lock
from wide_transfer.transport_learner import CheckedTrials


@cache
def shortest_cover(blocks, goal_rows):
    shapes = np.asarray(blocks).reshape(BLOCKS, 3, 3)
    required = (1 << (goal_rows * GRID)) - 1
    placements = {cell: [] for cell in range(goal_rows * GRID)}
    for index, (piece, rotation, row, column) in enumerate(PLACEMENTS):
        shape = np.rot90(shapes[piece], -rotation)
        footprint = sum(1 << ((row + i) * GRID + column + j) for i, j in zip(*np.nonzero(shape), strict=True))
        for cell, covers in placements.items():
            if (1 << cell) & footprint:
                covers.append((footprint, 1 << piece, index))

    @cache
    def search(occupied, used, remaining):
        if occupied & required == required:
            return ()
        if not remaining:
            return None
        cells = [index for index in placements if not occupied & (1 << index)]
        choices = ([move for move in placements[cell] if not (move[0] & occupied or move[1] & used)] for cell in cells)
        for footprint, piece, index in min(choices, key=len):
            rest = search(occupied | footprint, used | piece, remaining - 1)
            if rest is not None:
                return (index, *rest)
        return None

    for count in range(1, BLOCKS + 1):
        path = search(0, 0, count)
        if path is not None:
            return path
    return None


def win_probability(path, regime):
    if path is None or 2 * len(path) > HORIZON - 1:
        return 0.
    if regime != "dynamics":
        return 1.
    count = len(path)
    attempts = HORIZON - 1 - count
    return sum(comb(attempts, steps) * .88**steps * .12**(attempts - steps) for steps in range(count, attempts + 1))


def replay(world, task, path, regime):
    if path is not None:
        for _ in range(HORIZON - 1):
            index = next(index for index in path if not bool(task.state.placed_blocks[PLACEMENTS[index][0]]))
            select, place = divmod(index, POSITION_COUNT)
            command = select if task.pending is None else place
            if regime == "actions":
                command = (command - REMAP) % len(COMMANDS)
            _, outcome = world.step(command)
            if outcome.done:
                return outcome.reward
    _, outcome = world.step(FALLBACK)
    if not outcome.done:
        raise ValueError("the exact placement replay exceeded the protected horizon")
    return outcome.reward


def study(regime, output):
    seal = lock()
    family = "flat_pack"
    floor = FAMILIES[family].baseline
    goal_rows = 3 if regime == "objective" else GRID
    rows = []
    for draw in WITNESS_DRAWS:
        world = NativeEpisodes(family, regime, 0, f"structural-native-witness:{family}:{draw}")
        checked = CheckedTrials(world)
        try:
            checked.reset()
            blocks = tuple(tuple(block.ravel()) for block in np.asarray(world.task.state.blocks != 0))
            path = shortest_cover(blocks, goal_rows)
            probability = win_probability(path, regime)
            native = replay(checked, world.task, path, regime)
            expected = floor + (1 - floor) * probability
            if world.blocked or not floor <= native <= 1 or (regime != "dynamics" and native != expected):
                raise ValueError("the conditional oracle disagreed with checked native placement")
            rows.append(dict(family=family, regime=regime, draw=draw, lock=seal, expected_payout=expected,
                             placements=None if path is None else len(path), value=native, spent=world.spent))
        finally:
            world.close()
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "oracle.csv", [dict(family=family, regime=regime, lock=seal, draws=len(rows),
                                          feasible=sum(row["placements"] is not None for row in rows),
                                          expected_payout=mean(row["expected_payout"] for row in rows),
                                          value=mean(row["value"] for row in rows))])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regime", choices=REGIMES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    study(**vars(parser.parse_args()))
