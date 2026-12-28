"""Evaluate feasible controls using exact native state and simulator dynamics."""

import argparse
from collections import deque
from functools import cache
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.repeated_action_panel import RepeatedActionEpisodes, regimes


FAMILIES = ("cube", "fetch_slide")
DRAWS = range(892000, 892032)


def inverse(action):
    return action - action % 3 + (1, 0, 2)[action % 3]


@cache
def cube_transitions():
    import jax
    from jumanji.environments.logic.rubiks_cube.utils import make_solved_cube, rotate_cube

    rotate = jax.jit(rotate_cube)
    labels = np.arange(24, dtype=np.int8).reshape(6, 2, 2)
    permutations = [np.asarray(rotate(labels, action)).ravel() for action in range(18)]
    target = np.asarray(make_solved_cube(2), dtype=np.uint8).tobytes()
    return permutations, target


@cache
def goal_side(target):
    moves, _ = cube_transitions()
    paths = {target: ()}
    queue = deque([target])
    while queue:
        state = queue.popleft()
        suffix = paths[state]
        if len(suffix) == 3:
            continue
        cube = np.frombuffer(state, dtype=np.uint8)
        for action, permutation in enumerate(moves):
            neighbor = cube[permutation].tobytes()
            if neighbor not in paths:
                paths[neighbor] = (inverse(action), *suffix)
                queue.append(neighbor)
    return paths


def cube_plan(start, target):
    moves, _ = cube_transitions()
    paths = goal_side(target)
    queue = deque([(start, ())])
    visited = {start}
    while queue:
        state, prefix = queue.popleft()
        if state in paths:
            return (*prefix, *paths[state])
        if len(prefix) == 4:
            continue
        cube = np.frombuffer(state, dtype=np.uint8)
        for action, permutation in enumerate(moves):
            successor = cube[permutation].tobytes()
            if successor not in visited:
                visited.add(successor)
                queue.append((successor, (*prefix, action)))
    return None


def cube(world, regime):
    _, default_target = cube_transitions()
    target = np.asarray(world.task.alternate, dtype=np.uint8).tobytes() if regime == "objective" else default_target
    for _ in range(world.interface.horizon - 1):
        state = np.asarray(world.task.state.cube, dtype=np.uint8).tobytes()
        path = cube_plan(state, target)
        if path is None:
            break
        chosen = path[0] if path else 0
        actual = inverse(chosen) if regime == "actions" else chosen
        result = world.step(actual)[1]
        if result.done:
            return result.reward
    return world.step(world.interface.fallback)[1].reward


def slide_plan(world, regime):
    import mujoco

    task = world.task
    native = task.env.unwrapped
    model, data = native.model, native.data
    state_type = mujoco.mjtState.mjSTATE_INTEGRATION
    original = np.empty(mujoco.mj_stateSize(model, state_type))
    mujoco.mj_getState(model, data, original, state_type)
    initial = native._get_obs()
    puck, goal = initial["achieved_goal"], initial["desired_goal"]
    direction = goal[:2] - puck[:2]
    norm = np.linalg.norm(direction)
    if norm <= native.distance_threshold:
        return [0]
    direction /= norm
    commands = np.asarray(task.commands)
    controls = 0.05 * commands[:, :3]
    factor = 1.8 if regime == "dynamics" else 1.0
    for geom, friction in zip(task.contacts, task.friction, strict=True):
        geom.friction[:] = factor * friction

    def restore():
        mujoco.mj_setState(model, data, original, state_type)
        mujoco.mj_forward(model, data)

    def simulate(angle, offset, height, duration):
        rotate = np.array(((np.cos(angle), -np.sin(angle)), (np.sin(angle), np.cos(angle))))
        aim = rotate @ direction
        behind = puck[:2] - offset * aim
        approach = np.array((*behind, puck[2] + 0.09))
        contact = np.array((*behind, puck[2] + height))
        shove = np.array((0.05 * aim[0], 0.05 * aim[1], 0.0))
        phase = pushing = 0
        readout, path = initial, []
        for _ in range(world.interface.horizon - 1):
            gripper = readout["observation"][:3]
            if phase == 0 and np.linalg.norm(approach - gripper) <= 0.028:
                phase = 1
            if phase == 1 and np.linalg.norm(contact - gripper) <= 0.025:
                phase = 2
            if phase == 2 and pushing >= duration:
                phase = 3
            target = approach - gripper if phase == 0 else contact - gripper if phase == 1 else shove
            action = int(np.argmin(np.sum((controls - target) ** 2, axis=1))) if phase < 3 else 0
            pushing += int(phase == 2)
            readout, _, _, _, info = native.step(commands[action])
            path.append(action)
            if info["is_success"]:
                return path
        return ()

    try:
        for params in product((0.0, -0.20, 0.20), (0.055, 0.075), (0.0, 0.015), (3, 9, 18)):
            restore()
            path = simulate(*params)
            if path:
                if regime == "actions":
                    flip = np.array((-1, -1, 1, 1))
                    path = [int(np.flatnonzero(np.all(commands == commands[action] * flip, axis=1))[0]) for action in path]
                return path
    finally:
        restore()
    return ()


def fetch_slide(world, regime):
    for action in slide_plan(world, regime):
        result = world.step(action)[1]
        if result.done:
            return result.reward
    return world.step(world.interface.fallback)[1].reward


def value(family, regime, draw):
    world = RepeatedActionEpisodes(family, regime, 0, f"repeated-witness:{family}:{draw}")
    try:
        world.reset()
        return cube(world, regime) if family == "cube" else fetch_slide(world, regime)
    finally:
        world.close()


def develop(family, regime, output):
    output.mkdir(parents=True, exist_ok=True)
    rows = [dict(family=family, regime=regime, draw=draw, value=value(family, regime, draw)) for draw in DRAWS]
    write_csv(output / "draws.csv", rows)
    write_csv(output / "witness.csv", [dict(family=family, regime=regime, draws=len(rows),
                                           success=sum(row["value"] == 1.0 for row in rows),
                                           value=mean(row["value"] for row in rows))])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--regime", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.regime not in regimes(args.family):
        parser.error("regime does not belong to this family")
    develop(args.family, args.regime, args.output)
