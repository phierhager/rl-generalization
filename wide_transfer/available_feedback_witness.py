"""Measure feasibility using independent native-state policies and the same commands."""

import argparse
from collections import deque
from functools import cache
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from online_split_audit import lower_mean
from wide_transfer.available_feedback_evaluation import WITNESS_DRAWS
from wide_transfer.available_feedback_panel import AvailableEpisodes, FAMILIES, FORAGE_SIZE, WALK_TORQUE, oracle_upper
from wide_transfer.panel import REGIMES
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.verify_available_feedback import verify_available_feedback


QUALIFIED = tuple(family for family, spec in FAMILIES.items() if spec.qualified)
WIRE_MOVES = ((0, 0), (-1, 0), (0, 1), (1, 0), (0, -1))
FORAGE_MOVES = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))


def offset(point, move):
    return point[0] + move[0], point[1] + move[1]


def command_index(task, mode, command):
    return task.actions.index(task.remap(command) if mode == "actions" else command)


@cache
def solved_layout(horizon):
    import jax

    from wide_transfer.available_feedback_panel import cooperative_task

    task, _, _, _ = cooperative_task("connector", horizon)

    @jax.jit
    def layout(key):
        _, board_key = jax.random.split(key)
        return task._generator.generate_board(board_key)[0]

    return layout


class WireWitness:
    def __init__(self, task, mode, horizon):
        self.task, self.mode = task, mode
        grid = np.asarray(solved_layout(horizon)(task.key))
        self.paths = [self.towards_target(grid, agent, tuple(target))
                      for agent, target in enumerate(np.asarray(task.state.agents.target))]

    @staticmethod
    def towards_target(grid, agent, target):
        first = 3 * agent + 1
        reachable = {tuple(cell) for cell in np.argwhere((grid >= first) & (grid < first + 3))}
        agenda, moves = deque([target]), {target: 0}
        while agenda:
            position = agenda.popleft()
            for action, delta in enumerate(WIRE_MOVES[1:], start=1):
                predecessor = position[0] - delta[0], position[1] - delta[1]
                if predecessor in reachable and predecessor not in moves:
                    moves[predecessor] = action
                    agenda.append(predecessor)
        return moves

    def action(self):
        positions = np.asarray(self.task.state.agents.position)
        command = tuple(path.get(tuple(point), 0) for path, point in zip(self.paths, positions, strict=True))
        return command_index(self.task, self.mode, command)


def near(point, food):
    return abs(point[0] - food[0]) + abs(point[1] - food[1]) == 1


class ForageWitness:
    def __init__(self, task, mode, _horizon):
        self.task, self.mode, self.plan = task, mode, {}
        self.previous_food = None

    @staticmethod
    def search(start, food):
        agenda = deque([start])
        previous = {start: None}
        while agenda:
            positions = agenda.popleft()
            if any(near(positions[0], meal) and near(positions[1], meal) for meal in food):
                steps = {positions: (5, 5)}
                while previous[positions] is not None:
                    source, command = previous[positions]
                    steps[source] = command
                    positions = source
                return steps
            for agent, position in enumerate(positions):
                other = positions[1 - agent]
                for action, delta in enumerate(FORAGE_MOVES[1:], start=1):
                    moved = offset(position, delta)
                    if moved == other or moved in food or not all(0 <= x < FORAGE_SIZE for x in moved):
                        continue
                    successor = (moved, other) if agent == 0 else (other, moved)
                    if successor not in previous:
                        command = (action, 0) if agent == 0 else (0, action)
                        previous[successor] = positions, command
                        agenda.append(successor)
        return {}

    def action(self):
        state = self.task.state
        food = frozenset(map(tuple, np.asarray(state.food_items.position)[~np.asarray(state.food_items.eaten)]))
        positions = tuple(map(tuple, np.asarray(state.agents.position)))
        if food != self.previous_food or positions not in self.plan:
            self.plan = self.search(positions, food)
            self.previous_food = food
        return command_index(self.task, self.mode, self.plan.get(positions, (0, 0)))


class WalkerWitness:
    def __init__(self, task, mode, _horizon):
        from gymnasium.envs.box2d.bipedal_walker import BipedalWalkerHeuristics

        self.task = task
        self.native = BipedalWalkerHeuristics()
        self.native.a = np.zeros(4)
        self.commands = task.actions[:, [2, 3, 0, 1]] if mode == "actions" else task.actions
        if mode == "dynamics":
            self.commands = WALK_TORQUE * self.commands
        self.residual = np.zeros(4)

    def action(self):
        wanted = self.native.step_heuristic(self.task.native_observation) + self.residual
        choice = int(np.square(self.commands - wanted).sum(axis=1).argmin())
        self.residual = np.clip(wanted - self.commands[choice], -.35, .35)
        return choice


def trial(family, mode, draw):
    seed = f"available-feedback-witness:{family}:{draw}"
    environment = AvailableEpisodes(family, mode, 0, seed)
    try:
        world = CheckedTrials(environment)
        horizon, fallback = world.interface.horizon, world.interface.fallback
        world.reset()
        policy_type = {"connector": WireWitness, "bipedal_walker": WalkerWitness, "level_foraging": ForageWitness}[family]
        policy = policy_type(environment.task, mode, horizon)
        for remaining in range(horizon, 0, -1):
            _, outcome = world.step(policy.action() if remaining > 1 else fallback)
            if outcome.done:
                break
        if world.spent > horizon + 1 or environment.blocked:
            raise ValueError("the native feasibility policy left its registered interface")
        return dict(family=family, regime=mode, draw=draw, value=outcome.reward, steps=world.spent,
                    gain=outcome.reward > world.interface.fixed_retreat)
    finally:
        environment.close()


def study(family, mode, output):
    verify_available_feedback()
    rows = [trial(family, mode, draw) for draw in WITNESS_DRAWS]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    floor = FAMILIES[family].baseline
    scaled = [(row["value"] - floor) / (1 - floor) for row in rows]
    lower = floor + (1 - floor) * lower_mean(scaled, .05 / (len(QUALIFIED) * len(REGIMES)))
    write_csv(output / "native-witness.csv", [dict(family=family, regime=mode, draws=len(rows),
                                                   value=mean(row["value"] for row in rows), lower=lower,
                                                   gains=sum(row["gain"] for row in rows),
                                                   upper=oracle_upper(family, mode, WITNESS_DRAWS[0]))])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=QUALIFIED, required=True)
    parser.add_argument("--regime", choices=REGIMES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.regime, args.output)
