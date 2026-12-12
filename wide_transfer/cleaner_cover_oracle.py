"""Verify the wall-readout coverage oracle throughout the Cleaner panel."""

import argparse
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.certified_feedback_switch_study import WITNESS_DRAWS
from wide_transfer.learned_readout_memory_development import raw
from wide_transfer.panel import REGIMES
from wide_transfer.public_readout_development import expose_public
from wide_transfer.temporal_portfolio_cleaner import COLS, JOINT, MOVES, REMAP, ROWS, WALL
from wide_transfer.temporal_portfolio_panel import NativeEpisodes, lock
from wide_transfer.transport_learner import CheckedTrials


FAMILY = "cleaner"


def neighbors(walls, position):
    for action, (dr, dc) in enumerate(MOVES):
        row, column = position[0] + dr, position[1] + dc
        if 0 <= row < ROWS and 0 <= column < COLS and not walls[row, column]:
            yield action, (row, column)


def covering_route(walls, origin):
    """Follow a spanning tree, paying at most twice for each tree edge."""
    visited = {origin}
    route = []

    def visit(position):
        for action, cell in neighbors(walls, position):
            if cell in visited:
                continue
            visited.add(cell)
            route.append(action)
            visit(cell)
            route.append((action + 2) % len(MOVES))

    visit(origin)
    if len(visited) != np.count_nonzero(~walls):
        raise ValueError("a generated board was not connected")
    return route


def replay(draw, regime):
    seed = f"temporal-native-witness:{FAMILY}:{draw}"
    native = expose_public(NativeEpisodes(FAMILY, regime, 0, seed))
    try:
        world = CheckedTrials(native)
        vector = raw(world.reset())
        walls = vector[:ROWS * COLS].reshape(ROWS, COLS) == WALL
        origin = tuple(int(value) for value in vector[ROWS * COLS:ROWS * COLS + 2])
        route = covering_route(walls, origin)
        if not route or len(route) > world.interface.horizon - 1:
            raise ValueError("the fixed coverage plan exceeds the registered native horizon")
        for index, lead in enumerate(route, start=1):
            companion = tuple(int(value) for value in vector[-2:])
            selected, _ = next(neighbors(walls, companion))
            command = JOINT.index((lead, selected))
            if regime == "actions":
                command = (command - REMAP) % len(JOINT)
            _, outcome = world.step(command)
            if outcome.done:
                if outcome.reward != 1. or native.blocked:
                    raise ValueError("the feasible coverage plan failed a native replay")
                return index, len(route)
            vector = raw(outcome.observation)
        raise ValueError("the native payoff was missing after complete board coverage")
    finally:
        native.close()


def study(output):
    seal = lock()
    rows = []
    for regime in REGIMES:
        for draw in WITNESS_DRAWS:
            used, planned = replay(draw, regime)
            rows.append(dict(family=FAMILY, regime=regime, draw=draw, used=used, planned=planned, value=1., lock=seal))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "coverage-oracle.csv", [
        dict(family=FAMILY, regime=regime, draws=len(group), expected_payout=1., lock=seal,
             mean_decisions=mean(row["used"] for row in group), max_decisions=max(row["used"] for row in group))
        for regime in REGIMES if (group := [row for row in rows if row["regime"] == regime])
    ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    study(**vars(parser.parse_args()))
