"""Measure warehouse delivery when shelf requests must be discovered by trial."""

import argparse
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.certified_feedback_switch_study import WITNESS_DRAWS
from wide_transfer.motion_portfolio_panel import NativeEpisodes, lock
from wide_transfer.motion_portfolio_warehouse import AGENTS, COLS, JOINT, LOAD, NOOP, ROWS, routes, to_bay
from wide_transfer.public_readout_development import expose_public
from wide_transfer.transport_learner import CheckedTrials


ARMS = ("one_robot", "two_available")


def public_state(observation):
    state = observation.public[:ROWS * COLS + 4 * AGENTS].astype(int)
    occupied = {tuple(cell) for cell in np.argwhere(state[:ROWS * COLS].reshape(ROWS, COLS) > 0)}
    robots = tuple(map(tuple, state[ROWS * COLS:].reshape(AGENTS, 4).tolist()))
    return occupied, robots


def unload(start, occupied, storage, parked):
    available = storage - occupied - parked
    reachable = routes(start, (occupied - {start[:2]}) | parked)
    choices = [(len(path), pose, path) for pose, path in reachable.items() if pose[:2] in available]
    return min(choices, default=None)


def delivery(observation, storage, pending, bays, actors):
    occupied, robots = public_state(observation)
    options = []
    for index in actors:
        robot = robots[index]
        parked = {pose[:2] for other, pose in enumerate(robots) if other != index}
        start, prefix, layout = robot[:3], (), occupied
        if robot[3]:
            old = unload(start, occupied, storage, parked)
            if old is None:
                continue
            _, empty, path = old
            layout = (occupied - {start[:2]}) | {empty[:2]}
            start, prefix = empty, (*path, LOAD)
        for pose, path in routes(start, parked).items():
            target = pose[:2]
            if target not in pending:
                continue
            carry = to_bay(pose, (layout - {target}) | parked, bays)
            if carry is not None:
                plan = (*prefix, *path, LOAD, *carry)
                options.append((len(plan), index, target, plan))
    return min(options, default=None)


def replay(arm, draw):
    source = expose_public(NativeEpisodes("robot_warehouse", "observation", 0, f"motion-native-witness:robot_warehouse:{draw}"))
    try:
        world = CheckedTrials(source)
        observation = world.reset()
        storage, _ = public_state(observation)
        pending, permitted = set(storage), tuple(range(AGENTS))
        remaining, tested, switches = world.interface.horizon - 1, 0, 0
        previous_actor = None
        outcome = None
        while remaining > 0 and pending and (outcome is None or not outcome.done):
            plan = delivery(observation, storage, pending, source.task.bays, permitted)
            if plan is None or plan[0] > remaining:
                break
            length, actor, target, moves = plan
            remaining -= length
            switches += previous_actor is not None and previous_actor != actor
            previous_actor = actor
            if arm == "one_robot":
                permitted = (actor,)
            for index, move in enumerate(moves, 1):
                commands = [NOOP] * AGENTS
                commands[actor] = move
                _, outcome = world.step(JOINT.index(tuple(commands)))
                observation = outcome.observation
                if outcome.done:
                    break
            if index == length:
                tested += 1
                pending.remove(target)
                if not outcome.done:
                    _, robots = public_state(observation)
                    if robots[actor][:2] not in source.task.bays or not robots[actor][3]:
                        raise ValueError("a realized delivery diverged from its public plan")
        if outcome is None or not outcome.done:
            _, outcome = world.step(world.interface.fallback)
        if source.blocked or world.spent > world.interface.horizon + 1:
            raise ValueError("public warehouse planning exceeded its action or horizon limits")
        return dict(family="robot_warehouse", regime="observation", arm=arm, draw=draw, value=outcome.reward,
                    spent=world.spent, tested=tested, switched_robots=switches)
    finally:
        source.close()


def study(output):
    lock()
    rows = [replay(arm, draw) for arm, draw in product(ARMS, WITNESS_DRAWS)]
    cells = []
    for arm in ARMS:
        group = [row for row in rows if row["arm"] == arm]
        cells.append(dict(family="robot_warehouse", regime="observation", arm=arm,
                          draws=len(group), success=sum(row["value"] == 1. for row in group),
                          **{name: mean(row[name] for row in group) for name in ("value", "spent", "tested", "switched_robots")}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "warehouse-public-information.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    study(parser.parse_args().output)
