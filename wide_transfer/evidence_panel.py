"""Adapters for the second preregistered external panel."""

from dataclasses import dataclass
from functools import cache
from itertools import product
from random import Random

import numpy as np

from online_study.worlds import Interface, Outcome
from wide_transfer.core import episode
from wide_transfer.encoding import category, mesh, numeric
from wide_transfer.panel import FALLBACK, REGIMES, RETREAT, revise, shifted


@dataclass(frozen=True)
class Family:
    horizon: int
    baseline: float = 0.25
    exact: bool = True


FAMILIES = {"cartpole": Family(300, exact=False), "tictactoe": Family(5), "memory_chain": Family(25)}
BOARD_REMAP = (4, 0, 8, 2, 6, 1, 7, 3, 5)
EMPTY_BOARD = (0,) * 9


class Cartpole:
    def __init__(self, rng, spec):
        from dm_control import suite

        self.rng = rng
        self.env = suite.load("cartpole", "swingup_sparse", task_kwargs={"random": rng.getrandbits(32)})
        space = self.env.action_spec()
        self.actions = mesh(np.broadcast_to(space.minimum, space.shape), np.broadcast_to(space.maximum, space.shape))
        self.physics = self.env.physics
        self.gear = self.physics.model.actuator_gear.copy()
        self.low = np.array([-1.8, -1.0, -1.0, -np.inf, -np.inf])
        self.high = np.array([1.8, 1.0, 1.0, np.inf, np.inf])

    def read(self, observation, regime, active):
        values = np.concatenate((observation["position"], observation["velocity"]))
        if regime == "observation" and active:
            values[-2:] = 0
        return revise(numeric(values, self.low, self.high), regime, active)

    def reset(self, regime, active):
        self.env.task.random.seed(self.rng.getrandbits(32))
        return self.read(self.env.reset().observation, regime, active)

    def step(self, action, regime, active):
        control = self.actions[action]
        if regime == "actions" and active:
            control = -control
        multiplier = 0.65 if regime == "dynamics" and active else 1.0
        self.physics.model.actuator_gear[:] = multiplier * self.gear
        result = self.env.step(control)
        success = bool(result.reward and result.reward >= 0.999)
        if regime == "objective" and active:
            success = success and abs(self.physics.cart_position()) <= 0.10
        return self.read(result.observation, regime, active), float(success), success or result.last()

    def close(self):
        self.env.close()


@cache
def board_type():
    from pettingzoo.classic.tictactoe.board import Board

    return Board


@cache
def board_play(squares, player, action):
    board = board_type()()
    board.squares = list(squares)
    if action not in board.legal_moves():
        return squares, -3
    board.play_turn(player, action)
    return tuple(board.squares), board.game_status()


@cache
def board_obs(squares, regime, active):
    if regime == "observation" and active:
        squares = tuple(3 if i % 3 == 2 else mark for i, mark in enumerate(squares))
    return revise(category(squares), regime, active)


def board_reward(status, reverse):
    if status == -3:
        return 0.0
    if status == -1:
        return 0.5
    return float(status == int(reverse))


@cache
def board_after(squares, token, regime, active):
    action = BOARD_REMAP[token] if regime == "actions" and active else token
    entered, status = board_play(squares, 0, action)
    reverse = regime == "objective" and active
    if status != -2:
        return ((1.0, entered, board_reward(status, reverse)),)
    moves = [board_play(entered, 1, action) for action, mark in enumerate(entered) if mark == 0]
    weights = [4 if regime == "dynamics" and active and status == 1 else 1 for _, status in moves]
    total = sum(weights)
    return tuple((weight / total, final, None if status == -2 else board_reward(status, reverse))
                 for weight, (final, status) in zip(weights, moves, strict=True))


class TicTacToe:
    actions = tuple(range(9))

    def __init__(self, rng, spec):
        self.rng = rng
        self.squares = EMPTY_BOARD

    def reset(self, regime, active):
        self.squares = EMPTY_BOARD
        return board_obs(self.squares, regime, active)

    def step(self, action, regime, active):
        branches = board_after(self.squares, action, regime, active)
        selected = self.rng.choices(branches, [probability for probability, _, _ in branches], k=1)[0]
        _, self.squares, reward = selected
        returned = float(self.rng.random() < reward) if reward is not None else 0.0
        return board_obs(self.squares, regime, active), returned, reward is not None

    def close(self):
        pass


class MemoryChain:
    actions = (0, 1)

    def __init__(self, rng, spec):
        from bsuite.environments.memory_chain import MemoryChain as NativeMemoryChain

        self.rng = rng
        self.delay = spec.horizon - 1
        self.env = NativeMemoryChain(memory_length=self.delay, num_bits=2, seed=rng.getrandbits(32))
        self.forced = None

    def read(self, observation, regime, active):
        if regime == "observation" and active:
            observation = observation.copy()
            observation[0, 2:] = 0
        return revise(category(observation), regime, active)

    def reset(self, regime, active):
        self.env._rng.seed(self.rng.getrandbits(32))
        observation = self.env.reset().observation
        if self.forced is not None:
            context, query = self.forced
            self.env._context, self.env._query = np.asarray(context), query
            observation = self.env._get_observation()
        return self.read(observation, regime, active)

    def step(self, action, regime, active):
        if regime == "actions" and active:
            action = 1 - action
        noise = regime == "dynamics" and active and self.env._timestep >= self.delay
        if noise and self.forced is None and self.rng.random() < 0.25:
            action = 1 - action
        result = self.env.step(action)
        done = result.last()
        reward = float(result.reward > 0) if done else 0.0
        if regime == "objective" and active and done:
            reward = 1 - reward
        if noise and self.forced is not None and done:
            reward = 0.25 + 0.50 * reward
        return self.read(result.observation, regime, active), reward, done

    def close(self):
        pass


class EvidenceEpisodes:
    def __init__(self, family, regime, switch, seed):
        spec = FAMILIES[family]
        constructor = {"cartpole": Cartpole, "tictactoe": TicTacToe, "memory_chain": MemoryChain}[family]
        self.task = constructor(Random(seed), spec)
        actions = (*range(len(self.task.actions)), FALLBACK)
        self.interface = Interface(spec.horizon, FALLBACK, actions, actions)
        self.regime, self.switch, self.baseline = regime, switch, spec.baseline
        self.spent = self.blocked = 0
        self.start = self.mixed_start = None

    def reset(self):
        self.start = self.spent
        self.spent += 1
        return self.task.reset(self.regime, shifted(self.regime, self.switch, self.start))

    def step(self, action):
        if self.start is None:
            raise RuntimeError("step requires an active episode")
        active = shifted(self.regime, self.switch, self.spent)
        if active and self.spent == self.switch and self.start < self.switch:
            self.mixed_start = self.start
        self.spent += 1
        if action not in self.interface.protected:
            action = FALLBACK
            self.blocked += 1
        if action == FALLBACK:
            outcome = Outcome(RETREAT, self.baseline, 0, True)
        else:
            observation, reward, done = self.task.step(action, self.regime, active)
            outcome = Outcome(observation, reward, 0, done)
        if outcome.done:
            self.truncate()
        return action, outcome

    def truncate(self):
        self.start = None

    def close(self):
        self.task.close()


@cache
def board_oracle(regime, squares=EMPTY_BOARD):
    active = regime != "stationary"
    values = [FAMILIES["tictactoe"].baseline]
    for action in range(9):
        values.append(sum(p * (board_oracle(regime, successor) if value is None else value)
                          for p, successor, value in board_after(squares, action, regime, active)))
    return max(values)


def board_value(controller, regime, switch=0):
    baseline, horizon = FAMILIES["tictactoe"].baseline, FAMILIES["tictactoe"].horizon

    def recurse(squares, context, step, alarm):
        active = shifted(regime, switch, step)
        action = controller.action(context, horizon - step + 1, alarm)
        if action == FALLBACK:
            return (1.0, baseline) if step >= switch else (0.0, 0.0)
        total, result = 0.0, 0.0
        for weight, state, reward in board_after(squares, action, regime, active):
            if reward is None:
                observation = board_obs(state, regime, active)
                failed = alarm or controller.contradiction(context, action, Outcome(observation, 0.0, 0, False))
                following = controller.representation.advance(context, action, observation)
                count, value = recurse(state, following, step + 1, failed)
            else:
                count, value = (1.0, reward) if step >= switch else (0.0, 0.0)
            total += weight * count
            result += weight * value
        return total, result

    readout = board_obs(EMPTY_BOARD, regime, shifted(regime, switch, 0))
    count, value = recurse(EMPTY_BOARD, controller.representation.start(readout), 1, False)
    return value / count if count else None


def memory_value(controller, regime, switch=0):
    environment = EvidenceEpisodes("memory_chain", regime, switch, "exact-scoring")
    values = []
    try:
        for context, query in product(product((0, 1), repeat=2), range(2)):
            environment.spent = 0
            environment.task.forced = context, query
            trial = episode(environment, environment.interface.horizon + 1, controller)
            if len(trial.trace) >= switch:
                values.append(trial.returned)
    finally:
        environment.close()
    return sum(values) / len(values) if values else None


def oracle(family, regime):
    if family == "memory_chain":
        value = {"observation": 0.5, "dynamics": 0.75}.get(regime, 1.0)
        return value, "exact observation-history optimum"
    if family == "tictactoe":
        kind = "full-board upper bound" if regime == "observation" else "exact full-board optimum"
        return board_oracle(regime), kind
    return 1.0, "bounded return upper bound"
