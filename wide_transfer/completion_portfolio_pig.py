"""Native stochastic banking with exact full- and public-history comparators."""

from collections import defaultdict
from functools import cache
import re

import numpy as np

from wide_transfer.envelope_panel import OUTSIDE
from wide_transfer.typed_portfolio import NumericalTokens


WIN, OPPONENT_BANK, GOAL_OTHER_MAX, HORIZON = 18, 7, 10, 31
ROLL, HOLD = range(2)
ACTIONS = (ROLL, HOLD)
FACES = tuple(range(1, 7))
SCORES = re.compile(r"Scores: (\d+) (\d+), Turn total: (\d+)")


@cache
def game():
    import pyspiel

    return pyspiel.load_game("pig", {"winscore": WIN, "diceoutcomes": len(FACES), "horizon": 1000})


def board(state):
    found = SCORES.match(str(state))
    if found is None:
        raise ValueError("the native Pig observation format changed")
    return tuple(map(int, found.groups()))


def succeeds(own, other, law):
    return own >= WIN and (law != "objective" or other <= GOAL_OTHER_MAX)


def weights(law):
    return (3, 1, 1, 1, 1, 1) if law == "dynamics" else (1,) * len(FACES)


@cache
def dice(law):
    mass = weights(law)
    return tuple(zip(FACES, (w / sum(mass) for w in mass), strict=True))


def banks(held, total):
    return total >= OPPONENT_BANK or held + total >= WIN


@cache
def opponent(held, total, law):
    if banks(held, total):
        return ((held + total, 1.),)
    outcomes = defaultdict(float)
    for face, chance in dice(law):
        children = ((held, 1.),) if face == 1 else opponent(held, total + face, law)
        for bank, mass in children:
            outcomes[bank] += chance * mass
    return tuple(sorted(outcomes.items()))


@cache
def full_optimum(own, other, total, left, law):
    if left <= 0 or other >= WIN:
        return 0., HOLD
    if own + total >= WIN:
        return float(succeeds(own + total, other, law)), HOLD

    def pass_turn(saved):
        return sum(chance * full_optimum(saved, after, 0, left - 1, law)[0]
                   for after, chance in opponent(other, 0, law))

    hold = pass_turn(own + total)
    roll = sum(chance * (pass_turn(own) if face == 1 else full_optimum(own, other, total + face, left - 1, law)[0])
               for face, chance in dice(law))
    return max((roll, ROLL), (hold, HOLD))


@cache
def public_other(completed_turns):
    if completed_turns == 0:
        return ((0, 1.),), 1.
    previous, _ = public_other(completed_turns - 1)
    masses = defaultdict(float)
    for bank, chance in previous:
        for after, outcome in opponent(bank, 0, "observation"):
            if after < WIN:
                masses[after] += chance * outcome
    survival = sum(masses.values())
    return tuple((bank, value / survival) for bank, value in sorted(masses.items())), survival


@cache
def public_optimum(own, total, turns, left):
    if left <= 0:
        return 0., HOLD
    if own + total >= WIN:
        return 1., HOLD
    _, survive = public_other(turns + 1)
    hold = survive * public_optimum(own + total, 0, turns + 1, left - 1)[0]
    roll = sum(chance * (survive * public_optimum(own, 0, turns + 1, left - 1)[0] if face == 1
                         else public_optimum(own, total + face, turns, left - 1)[0])
               for face, chance in dice("observation"))
    return max((roll, ROLL), (hold, HOLD))


def oracle(law, floor):
    probability = (public_optimum(0, 0, 0, HORIZON - 1)[0] if law == "observation"
                   else full_optimum(0, 0, 0, HORIZON - 1, law)[0])
    return floor + (1 - floor) * probability


class Pig:
    actions = ACTIONS

    def __init__(self, rng, spec):
        self.rng, self.floor = rng, spec.baseline
        self.encoder = NumericalTokens(np.full(4, -np.inf), np.full(4, np.inf))

    def read(self, law):
        first, second, total = board(self.native)
        raw = np.array((first, -1 if law == "observation" else second, total, HORIZON - 1 - self.elapsed))
        return self.encoder.read(raw, revision=law == "observation")

    def reset(self, regime, active):
        self.native = game().new_initial_state()
        self.elapsed = 0
        self.encoder.reset()
        return self.read(regime if active else "stationary")

    def play(self, command, law):
        legal = tuple(self.native.legal_actions())
        if legal not in (ACTIONS, (HOLD,)) or command not in legal:
            raise ValueError("the native Pig decision catalogue changed")
        self.native.apply_action(command)
        if self.native.is_chance_node():
            if tuple(self.native.legal_actions()) != tuple(range(len(FACES))):
                raise ValueError("the native Pig dice catalogue changed")
            self.native.apply_action(self.rng.choices(range(len(FACES)), weights(law))[0])

    def step(self, command, regime, active):
        law = regime if active else "stationary"
        chosen = 1 - command if law == "actions" else command
        self.elapsed += 1
        failure = 0. if regime in OUTSIDE else self.floor
        if chosen not in self.native.legal_actions():
            return self.read(law), failure, True
        self.play(chosen, law)
        while not self.native.is_terminal() and self.native.current_player() == 1:
            _, other, total = board(self.native)
            self.play(HOLD if banks(other, total) else ROLL, law)
        first, other, _ = board(self.native)
        reached = first >= WIN or other >= WIN
        if reached != self.native.is_terminal() or (reached and (self.native.returns()[0] > 0) != (first >= WIN)):
            raise ValueError("the analytical Pig stopping rule diverged from the native game")
        done = reached or self.elapsed >= HORIZON - 1
        return self.read(law), (1. if succeeds(first, other, law) else failure) if done else 0., done

    def close(self):
        pass


class PigWitness:
    def __init__(self, task, law):
        self.task, self.law = task, law

    def action(self):
        own, other, total = board(self.task.native)
        remaining = HORIZON - 1 - self.task.elapsed
        if self.law == "observation":
            if self.task.elapsed == 0:
                self.turns = 0
            elif total == 0:
                self.turns += 1
            _, choice = public_optimum(own, total, self.turns, remaining)
        else:
            _, choice = full_optimum(own, other, total, remaining, self.law)
        return 1 - choice if self.law == "actions" else choice
