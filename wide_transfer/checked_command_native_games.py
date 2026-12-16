"""Native Nim and Seaquest interfaces with bounded terminal payouts."""

from copy import deepcopy
from functools import cache
from random import Random

import numpy as np

from wide_transfer.archived_panel import SpatialToken, category
from wide_transfer.typed_portfolio import NumericalTokens


PILES, MAX_PILE, OPPONENT_STRENGTH = 4, 5, .65
NIM_HORIZON = 11
SEAQUEST_HORIZON, SEAQUEST_POINTS, SEAQUEST_STICK = 160, 3, .20
SEAQUEST_MASK = (3, 7)


@cache
def nim_moves(piles):
    return tuple((take - 1) * PILES + index for index, count in enumerate(piles) for take in range(1, count + 1))


def nim_after(piles, command):
    take, index = divmod(command, PILES)
    return (*piles[:index], piles[index] - take - 1, *piles[index + 1:])


@cache
def nim_winning(piles, misere):
    moves = nim_moves(piles)
    return (any(not nim_winning(nim_after(piles, move), misere) for move in moves) if moves else misere)


def nim_opponent(piles, misere):
    moves = nim_moves(piles)
    return next((m for m in moves if not nim_winning(nim_after(piles, m), misere)), moves[0])


@cache
def nim_oracle(piles, player, misere, strong):
    moves = nim_moves(piles)
    if not moves:
        winner = player if misere else 1 - player
        return float(winner == 0), None
    values = [nim_oracle(nim_after(piles, move), 1 - player, misere, strong)[0] for move in moves]
    if player == 0:
        best = max(range(len(values)), key=values.__getitem__)
        return values[best], moves[best]
    strategic = values[moves.index(nim_opponent(piles, misere))] if strong else 0.0
    weight = OPPONENT_STRENGTH if strong else 0.0
    return weight * strategic + (1 - weight) * sum(values) / len(values), None


@cache
def nim_game(piles):
    import pyspiel

    return pyspiel.load_game("nim", {"pile_sizes": ";".join(map(str, piles)), "is_misere": False})


class NimTask:
    actions = tuple(range(PILES * MAX_PILE))

    def __init__(self, rng, spec):
        self.rng, self.floor, self.protected = rng, spec.baseline, spec.qualified
        self.opposition = Random(rng.getrandbits(64))
        self.encoder = NumericalTokens(np.full(PILES + len(self.actions), -np.inf),
                                       np.full(PILES + len(self.actions), np.inf))

    def read(self, masked):
        counts = np.asarray(self.piles, dtype=float)
        mask = np.isin(self.actions, self.state.legal_actions()).astype(float)
        if masked:
            counts[::2] = -1
            mask[::2] = -1
        return self.encoder.read(np.r_[counts, mask], revision=masked)

    def reset(self, regime, active):
        self.piles = tuple(self.rng.randint(1, MAX_PILE) for _ in range(PILES))
        self.initial = self.piles
        self.state = nim_game(self.piles).new_initial_state()
        self.encoder.reset()
        return self.read(regime == "observation" and active)

    def apply(self, action):
        self.state.apply_action(action)
        self.piles = nim_after(self.piles, action)

    def step(self, command, regime, active):
        masked = regime == "observation" and active
        misere = regime == "objective" and active
        strong = regime == "dynamics" and active
        command = (command + 3) % len(self.actions) if regime == "actions" and active else command
        if command not in self.state.legal_actions():
            return self.read(masked), self.floor if self.protected else 0.0, True
        self.apply(command)
        if not self.state.is_terminal():
            if strong and self.opposition.random() < OPPONENT_STRENGTH:
                response = nim_opponent(self.piles, misere)
            else:
                response = self.opposition.choice(self.state.legal_actions())
            self.apply(response)
        done = self.state.is_terminal()
        won = done and ((self.state.returns()[0] > 0) != misere)
        return self.read(masked), (1.0 if won else self.floor) if done else 0.0, done

    def close(self):
        pass


class SeaquestTask:
    actions = tuple(range(6))

    def __init__(self, rng, spec):
        from minatar.environments.seaquest import Env

        self.rng, self.floor, self.horizon = rng, spec.baseline, spec.horizon
        self.commands = Random(rng.getrandbits(64))
        self.native = Env(ramping=True)
        self.encode_channels = 1 << np.arange(self.native.state_shape()[-1])

    def read(self, masked):
        state = self.native.state()
        if masked:
            state[:, :, SEAQUEST_MASK] = 0
        board = state @ self.encode_channels
        return SpatialToken(category(board), board)

    def reset(self, regime, active):
        self.native.random.seed(self.rng.getrandbits(32))
        self.native.reset()
        self.points = self.steps = self.last = 0
        self.surfaced = False
        return self.read(regime == "observation" and active)

    def advance(self, command, regime, active):
        action = (command + 2) % len(self.actions) if regime == "actions" and active else command
        if regime == "dynamics" and active and self.commands.random() < SEAQUEST_STICK:
            action = self.last
        self.last = action
        was_under = self.native.sub_y > 0
        reward, failed = self.native.act(action)
        self.points += float(reward)
        self.steps += 1
        self.surfaced |= was_under and self.native.sub_y == 0 and not failed
        success = self.surfaced if regime == "objective" and active else self.points >= SEAQUEST_POINTS
        finished = success or failed or self.steps >= self.horizon - 1
        payout = (1.0 if success and not failed else self.floor) if finished else 0.0
        return payout, finished

    def step(self, command, regime, active):
        reward, finished = self.advance(command, regime, active)
        return self.read(regime == "observation" and active), reward, finished

    def forecast(self, seed):
        world = deepcopy(self)
        world.native.random.seed(seed)
        world.commands.seed(seed ^ 0xC013)
        return world

    def close(self):
        pass
