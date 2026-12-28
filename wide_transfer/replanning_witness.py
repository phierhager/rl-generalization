"""Use only native solvability and independently fixed control for attainability checks."""

from statistics import mean

import numpy as np
from scipy.stats import binom

from confirmatory.study import write_csv, write_json
from wide_transfer.native_rings import ALTERNATE, HORIZON, TARGET, distances, move, starting_layers
from wide_transfer.replanning_panel import ReplanningEpisodes, regimes


WITNESS_DRAWS = range(994000, 994032)


def ring_bound():
    stationary = distances(TARGET)
    alternate = distances(ALTERNATE)
    starts = [board for layer in starting_layers() for board in layer]
    depth = max(stationary[board] for board in starts)
    shifted = max(alternate[board] for board in starts)
    moves = HORIZON - 1
    if max(shifted, depth) > moves:
        raise ValueError("the native shortest-path witness exceeds the registered deadline")
    return dict(states=len(stationary), maximum_initial_distance=depth, maximum_shifted_distance=shifted,
                stochastic_failure_upper=float(binom.sf((moves - depth) // 2, moves, 0.12 * 3 / 4)))


def ring_action(world, mode):
    board = world.task.board
    target = ALTERNATE if mode == "objective" else TARGET
    distance = distances(target)
    action = min(world.task.actions, key=lambda command: distance[move(board, command)])
    return (action - 1) % len(world.task.actions) if mode == "actions" else action


def lander_action(world, mode):
    from gymnasium.envs.box2d.lunar_lander import heuristic

    state = world.task.latest.copy()
    if mode == "objective":
        state[0] -= 0.075
    command = np.asarray(heuristic(world.task.native, state))
    if mode == "actions":
        command[1] *= -1
    return int(np.square(world.task.controls - command).sum(axis=1).argmin())


def feasible(family, mode, draw):
    world = ReplanningEpisodes(family, mode, 0, f"replanning-native-witness:{family}:{draw}")
    try:
        world.reset()
        planner = ring_action if family == "hungarian_rings" else lander_action
        for _ in range(world.interface.horizon - 1):
            _, outcome = world.step(planner(world, mode))
            if outcome.done:
                return outcome.reward, world.spent
        return world.step(world.interface.fallback)[1].reward, world.spent
    finally:
        world.close()


def witness(output):
    output.mkdir(parents=True, exist_ok=True)
    rows, cells = [], []
    for family in ("hungarian_rings", "continuous_lander"):
        for mode in regimes(family):
            group = [dict(family=family, regime=mode, draw=draw, value=value, steps=spent)
                     for draw in WITNESS_DRAWS for value, spent in (feasible(family, mode, draw),)]
            rows.extend(group)
            cells.append(dict(family=family, regime=mode, draws=len(group), success=sum(row["value"] == 1 for row in group),
                              value=mean(row["value"] for row in group), steps=mean(row["steps"] for row in group)))
    write_csv(output / "draws.csv", rows)
    write_csv(output / "witness.csv", cells)
    write_json(output / "rings-bound.json", ring_bound())
