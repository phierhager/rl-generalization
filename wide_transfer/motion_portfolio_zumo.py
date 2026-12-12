"""Simultaneous, irreversible spending in native OpenSpiel Oshi Zumo."""

from collections import defaultdict
from fractions import Fraction
from functools import cache

import numpy as np

from wide_transfer.envelope_panel import OUTSIDE
from wide_transfer.typed_portfolio import NumericalTokens


COINS, SIZE, ROUNDS, REMAP = 8, 2, 12, 3
HORIZON = ROUNDS + 1
EDGE, CENTER = 2 * SIZE + 2, SIZE + 1
START = (COINS, COINS, CENTER, ROUNDS)
ACTIONS = tuple(range(COINS + 1))
PUBLIC_START = (COINS, CENTER, ROUNDS, ((COINS, Fraction(1)),))


@cache
def game():
    import pyspiel

    return pyspiel.load_game("oshi_zumo", {"coins": COINS, "size": SIZE, "horizon": ROUNDS, "min_bid": 1})


def legal(coins):
    return tuple(range(1, coins + 1)) if coins else (0,)


def distribution(coins, law):
    actions = legal(coins)
    weights = [3 if law == "dynamics" and amount >= 2 else 1 for amount in actions]
    charge = sum(weights)
    return tuple(zip(actions, (Fraction(value, charge) for value in weights), strict=True))


def transition(state, mine, other):
    first, second, place, left = state
    return first - mine, second - other, place + (mine > other) - (mine < other), left - 1


def terminal(state):
    first, second, place, left = state
    return left == 0 or place in (0, EDGE) or first + second == 0


def succeeds(state, law):
    first, _, place, _ = state
    return place > CENTER and (law != "objective" or first >= 1)


@cache
def optimum(state, law):
    if terminal(state):
        return int(succeeds(state, law)), None
    first, second, _, _ = state
    opponent = distribution(second, law)
    return max((sum(chance * optimum(transition(state, own, other), law)[0] for other, chance in opponent), own)
               for own in legal(first))


def oracle(law, floor):
    gain = public_optimum(PUBLIC_START)[0] if law == "observation" else optimum(START, law)[0]
    return floor + (1 - floor) * float(gain)


def public_branches(state, bid):
    first, place, left, belief = state
    wins = Fraction(0)
    masses = defaultdict(lambda: defaultdict(Fraction))
    for coins, prior in belief:
        opponent = legal(coins)
        mass = prior / len(opponent)
        for other in opponent:
            child = transition((first, coins, place, left), bid, other)
            remaining, hidden, location, rounds = child
            if terminal(child):
                if succeeds(child, "observation"):
                    wins += mass
            else:
                masses[(remaining, location, rounds)][hidden] += mass
    branches = []
    for observed, latent in sorted(masses.items()):
        total = sum(latent.values())
        posterior = tuple((coins, mass / total) for coins, mass in sorted(latent.items()))
        branches.append((total, (*observed, posterior)))
    return wins, branches


@cache
def public_optimum(state):
    def quality(bid):
        wins, children = public_branches(state, bid)
        return wins + sum(mass * public_optimum(child)[0] for mass, child in children)

    return max((quality(bid), bid) for bid in legal(state[0]))


class Zumo:
    actions = ACTIONS

    def __init__(self, rng, spec):
        self.rng, self.floor = rng, spec.baseline
        self.encoder = NumericalTokens(np.full(4, -np.inf), np.full(4, np.inf))

    def read(self, law):
        own, other, place, left = self.position
        return self.encoder.read(np.array((own, -1 if law == "observation" else other, place, left)),
                                 revision=law == "observation")

    def reset(self, regime, active):
        self.native = game().new_initial_state()
        self.position = START
        self.encoder.reset()
        return self.read(regime if active else "stationary")

    def step(self, command, regime, active):
        law = regime if active else "stationary"
        own = (command + REMAP) % len(ACTIONS) if law == "actions" else command
        first, second, _, _ = self.position
        failure = 0. if regime in OUTSIDE else self.floor
        if own not in legal(first):
            return self.read(law), failure, True
        if tuple(self.native.legal_actions(0)) != legal(first) or tuple(self.native.legal_actions(1)) != legal(second):
            raise ValueError("the analytical bid catalogue diverged from the native game")
        bids, weights = zip(*distribution(second, law), strict=True)
        other = self.rng.choices(bids, weights)[0]
        self.native.apply_actions([own, other])
        self.position = transition(self.position, own, other)
        done = self.native.is_terminal()
        if done != terminal(self.position) or (done and (self.native.returns()[0] > 0) != succeeds(self.position, "stationary")):
            raise ValueError("the analytical terminal score diverged from the native game")
        return self.read(law), (1. if succeeds(self.position, law) else failure) if done else 0., done

    def close(self):
        pass


class ZumoWitness:
    def __init__(self, task, law):
        self.task, self.law = task, law

    def action(self):
        if self.law == "observation":
            own, _, place, left = self.task.position
            if left == ROUNDS:
                self.public = PUBLIC_START
            else:
                _, children = public_branches(self.public, self.bid)
                self.public = next(child for _, child in children if child[:3] == (own, place, left))
            _, self.bid = public_optimum(self.public)
            return self.bid
        _, bid = optimum(self.task.position, self.law)
        return (bid - REMAP) % len(ACTIONS) if self.law == "actions" else bid
