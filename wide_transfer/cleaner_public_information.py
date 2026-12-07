"""Compare masked cleaning with and without a record of visited tiles."""

import argparse
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import numpy as np
from jumanji.environments.routing.cleaner.constants import CLEAN

from confirmatory.study import write_csv
from wide_transfer.certified_feedback_switch_study import WITNESS_DRAWS
from wide_transfer.public_readout_development import expose_public
from wide_transfer.temporal_portfolio_cleaner import COLS, ROWS, MOVES, WALL, DIRTY, CleanerWitness
from wide_transfer.temporal_portfolio_panel import NativeEpisodes, lock
from wide_transfer.transport_learner import CheckedTrials


FAMILY = "cleaner"
REGIME = "observation"
ARMS = ("snapshot", "history")


def decode(observation, known_visits):
    layout = observation.public[:ROWS * COLS].astype(int).reshape(ROWS, COLS)
    agents = observation.public[ROWS * COLS:len(observation.public) // 2].astype(int).reshape(-1, 2)
    visits = {tuple(cell) for cell in agents}
    visits.update(known_visits)
    grid = layout.copy()
    grid[grid == -1] = DIRTY
    for row, col in visits:
        if grid[row, col] == WALL:
            raise ValueError("a publicly visited tile was marked as a wall")
        grid[row, col] = CLEAN
    mask = np.array([[0 <= row + dr < ROWS and 0 <= col + dc < COLS and grid[row + dr, col + dc] != WALL
                      for dr, dc in MOVES] for row, col in agents])
    return SimpleNamespace(grid=grid, agents_locations=agents, action_mask=mask), visits


def replay(draw, arm):
    seed = f"temporal-native-witness:{FAMILY}:{draw}"
    native = expose_public(NativeEpisodes(FAMILY, REGIME, 0, seed))
    try:
        world = CheckedTrials(native)
        readout = world.reset()
        visited = set()
        exact = decisions = 0
        policy = CleanerWitness(SimpleNamespace(state=None), REGIME)
        for _ in range(world.interface.horizon - 1):
            model, visits = decode(readout, visited)
            if arm == "history":
                visited = visits
            policy.task.state = model
            action = policy.action()
            # The simulator state is only used to verify the reconstruction.
            exact += np.array_equal(model.grid, np.asarray(native.task.state.grid))
            _, outcome = world.step(action)
            decisions += 1
            if outcome.done:
                break
            readout = outcome.observation
        if not outcome.done:
            _, outcome = world.step(world.interface.fallback)
        if native.blocked or not outcome.done or not world.interface.fixed_retreat <= outcome.reward <= 1.:
            raise ValueError("the public controller left the protected interface")
        if arm == "history" and exact != decisions:
            raise ValueError("public visits failed to reconstruct the hidden dirt")
        return outcome.reward, decisions, exact
    finally:
        native.close()


def study(output):
    seal = lock()
    rows = []
    for draw in WITNESS_DRAWS:
        for arm in ARMS:
            value, decisions, exact = replay(draw, arm)
            rows.append(dict(family=FAMILY, regime=REGIME, draw=draw, arm=arm, value=value,
                             decisions=decisions, exact=exact, lock=seal))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    cells = []
    for arm in ARMS:
        group = [row for row in rows if row["arm"] == arm]
        cells.append(dict(family=FAMILY, regime=REGIME, arm=arm, draws=len(group), lock=seal,
                          **{key: mean(row[key] for row in group) for key in ("value", "decisions", "exact")}))
    write_csv(output / "public-reconstruction.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    study(**vars(parser.parse_args()))
