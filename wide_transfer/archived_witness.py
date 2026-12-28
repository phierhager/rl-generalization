"""Evaluate independent feasible policies with native state and dynamics."""

import argparse
from collections import deque
from functools import cache
from heapq import heappop, heappush
from itertools import combinations, permutations
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.archived_panel import ArchiveEpisodes, regimes
from wide_transfer.stochastic_witness import swim_sequences


DRAWS = range(972000, 972032)
MOVES = ((-1, 0), (0, 1), (1, 0), (0, -1))
SEARCH_LIMIT = 20000


class PushPlanner:
    def __init__(self, board, required):
        self.required = required
        rows, cols = board.shape
        self.targets = set(map(int, np.flatnonzero(board.ravel() == 2)))
        self.edges = {}
        for row, col in np.argwhere(board != 1):
            self.edges[int(row * cols + col)] = tuple(int(r * cols + c)
                if 0 <= r < rows and 0 <= c < cols and board[r, c] != 1 else -1
                for dr, dc in MOVES for r, c in ((row + dr, col + dc),))
        distances = []
        for target in sorted(self.targets):
            distances.append(self.reverse_distances(target))
        self.distances = tuple(distances)
        self.assignments = tuple(tuple(zip(targets, boxes, strict=True))
                                 for targets in combinations(range(len(self.targets)), required)
                                 for boxes in permutations(range(len(self.targets)), required))
        self.estimate = cache(self.estimate)

    def reverse_distances(self, target):
        steps = {target: 0}
        queue = deque((target,))
        while queue:
            cell = queue.popleft()
            for direction, previous in enumerate(self.edges[cell]):
                if previous < 0 or previous in steps or self.edges[previous][direction] < 0:
                    continue
                steps[previous] = steps[cell] + 1
                queue.append(previous)
        return steps

    def estimate(self, boxes):
        costs = tuple(tuple(distance.get(box, float("inf")) for box in boxes) for distance in self.distances)
        return min(sum(costs[target][box] for target, box in turns) for turns in self.assignments)

    def walks(self, agent, boxes):
        paths = {agent: ()}
        queue = deque((agent,))
        while queue:
            cell = queue.popleft()
            for action, neighbor in enumerate(self.edges[cell]):
                if neighbor < 0 or neighbor in boxes or neighbor in paths:
                    continue
                paths[neighbor] = (*paths[cell], action)
                queue.append(neighbor)
        return paths

    def advance(self, state, action):
        player, boxes = state
        next_cell = self.edges[player][action]
        if next_cell < 0:
            return state
        if next_cell not in boxes:
            return next_cell, boxes
        other = self.edges[next_cell][action]
        if other < 0 or other in boxes:
            return state
        return next_cell, tuple(sorted((set(boxes) - {next_cell}) | {other}))

    def plan(self, initial, horizon):
        parent, best = {}, {initial: 0}
        queue = [(0, 0, initial)]
        for _ in range(SEARCH_LIMIT):
            if not queue:
                break
            _, length, state = heappop(queue)
            if length != best[state]:
                continue
            agent, boxes = state
            if len(self.targets.intersection(boxes)) >= self.required:
                segments = []
                while state in parent:
                    state, actions = parent[state]
                    segments.append(actions)
                return tuple(action for path in reversed(segments) for action in path)
            reach = self.walks(agent, boxes)
            for box in boxes:
                for action, destination in enumerate(self.edges[box]):
                    stand = self.edges[box][(action + 2) % 4]
                    if destination < 0 or destination in boxes or stand not in reach:
                        continue
                    actions = (*reach[stand], action)
                    moved = tuple(sorted((set(boxes) - {box}) | {destination}))
                    steps = length + len(actions)
                    successor = (box, moved)
                    distance = self.estimate(moved)
                    if steps >= best.get(successor, horizon + 1) or steps + distance > horizon:
                        continue
                    best[successor], parent[successor] = steps, (state, actions)
                    heappush(queue, (steps + 3 * distance, steps, successor))
        return ()


def boxoban_state(task):
    x, y = map(int, task.state.agent_location)
    board = np.asarray(task.state.variable_grid)
    return x * board.shape[1] + y, tuple(map(int, np.flatnonzero(board.ravel() == 4)))


def boxoban(world, mode):
    task = world.task
    planner = PushPlanner(np.asarray(task.fixed), 4 if mode == "objective" else 3)
    path, state, searches = (), boxoban_state(task), 0
    for remaining in range(world.interface.horizon - 1, 0, -1):
        if not path:
            if searches == 12:
                break
            path = planner.plan(state, remaining)
            searches += 1
        if not path:
            break
        action, *path = path
        prediction = planner.advance(state, action)
        command = (action - 1) % 4 if mode == "actions" else action
        _, outcome = world.step(command)
        if outcome.done:
            return outcome.reward
        state = boxoban_state(task)
        if prediction != state:
            path = ()
    return world.step(world.interface.fallback)[1].reward


def gaits(count, length, feedback, random):
    times = np.arange(length)[None, :, None]
    shape = (count, 1, len(feedback))
    frequency = random.uniform(2 * np.pi / 110, 2 * np.pi / 12, (count, 1, 1))
    signals = random.uniform(0.05, 1, shape) * np.sin(frequency * times + random.uniform(-np.pi, np.pi, shape))
    signals += random.uniform(-0.25, 0.25, shape)
    axis = np.abs(signals).argmax(axis=-1)
    strength = np.take_along_axis(signals, axis[:, :, None], axis=-1)[:, :, 0]
    return feedback[axis, (strength > 0).astype(int)]


def pulses(count, length, active, random):
    interval = int(random.choice((4, 8, 12, 18)))
    actions = random.choice(active, (count, (length + interval - 1) // interval))
    return np.repeat(actions, interval, axis=1)[:, :length]


def cheetah_plan(world, mode, seed, limit, incumbent):
    import mujoco
    from mujoco import rollout

    task = world.task
    physics = task.env.physics
    task.ground[:] = (0.55 if mode == "dynamics" else 1.0) * task.friction
    model = physics.model.ptr
    scratch = mujoco.MjData(model)
    state_type = mujoco.mjtState.mjSTATE_FULLPHYSICS
    initial = np.empty(mujoco.mj_stateSize(model, state_type))
    mujoco.mj_getState(model, physics.data.ptr, initial, state_type)
    coordinate = 1 + int(model.joint("rootx").qposadr[0])
    interval = round(task.env.control_timestep() / physics.timestep())
    direction = -1 if mode == "objective" else 1
    commands = np.asarray(task.controls)
    if mode == "actions":
        commands = np.roll(commands, 1, axis=1)
    rng = np.random.default_rng(Random(seed).getrandbits(64))
    feedback = np.asarray(task.feedback)
    active = np.r_[0, feedback.ravel()]
    steady = np.repeat(active[:, None], limit, axis=1)
    bank = np.vstack((gaits(96, limit, feedback, rng), pulses(80, limit, active, rng),
                      swim_sequences(64, limit, feedback, rng), steady))
    if len(incumbent):
        bank = np.vstack((np.pad(incumbent, (0, limit - len(incumbent))), bank))
    best_value, best_path = -float("inf"), ()
    rounds = 12 if len(incumbent) else 28
    needed = task.distance + (0.12 if mode == "dynamics" else 0.0)
    with rollout.Rollout() as simulator:
        for iteration in range(rounds):
            torque = np.repeat(commands[bank], interval, axis=1)
            trajectory, _ = simulator.rollout(model, scratch, initial, torque)
            displacement = direction * (trajectory[:, interval - 1::interval, coordinate] - task.origin)
            scores = displacement.max(axis=1)
            ranking = np.argsort(scores, kind="stable")
            leader = ranking[-1]
            if scores[leader] > best_value:
                best_value, best_path = scores[leader], bank[leader].copy()
            if best_value >= needed:
                return best_path
            selected = bank[ranking[-16:]]
            refined = selected[rng.integers(len(selected), size=144)].copy()
            for index, path in enumerate(refined):
                start = int(rng.integers(limit))
                length = int(rng.integers(3, 45 if iteration < 15 else 23))
                finish = min(limit, start + length)
                if index % 3:
                    path[start:finish] = rng.choice(active)
                else:
                    path[start:finish] = selected[rng.integers(len(selected)), start:finish]
            bank = np.vstack((selected, refined, gaits(48, limit, feedback, rng), pulses(48, limit, active, rng)))
    return best_path


def cheetah(world, mode, seed):
    incumbent = ()
    while world.spent < world.interface.horizon:
        limit = world.interface.horizon - world.spent
        actions = cheetah_plan(world, mode, f"{seed}:{world.spent}", limit, incumbent)
        commanded = actions[:24] if mode == "dynamics" else actions
        for action in commanded:
            _, outcome = world.step(int(action))
            if outcome.done:
                return outcome.reward
        if not len(commanded) or mode != "dynamics":
            break
        incumbent = actions[len(commanded):]
    return world.step(world.interface.fallback)[1].reward


def sample(family, mode, draw):
    seed = f"archive-native-witness:{family}:{draw}"
    world = ArchiveEpisodes(family, mode, 0, seed)
    try:
        world.reset()
        value = boxoban(world, mode) if family == "boxoban" else cheetah(world, mode, seed)
        return value, world.spent
    finally:
        world.close()


def study(family, mode, output):
    rows = [dict(family=family, regime=mode, draw=draw, value=value, interactions=spent)
            for draw in DRAWS for value, spent in (sample(family, mode, draw),)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "witness.csv", [dict(family=family, regime=mode, draws=len(rows),
                                           success=sum(row["value"] == 1 for row in rows),
                                           value=mean(row["value"] for row in rows),
                                           interactions=mean(row["interactions"] for row in rows))])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=("boxoban", "cheetah"), required=True)
    parser.add_argument("--regime", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.regime not in regimes(args.family):
        parser.error("regime does not belong to this family")
    study(args.family, args.regime, args.output)
