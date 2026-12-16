"""OpenSpiel bidding with private rolls and an exact public-information response."""

from collections import defaultdict
from functools import cache

import numpy as np

from wide_transfer.envelope_panel import OUTSIDE
from wide_transfer.typed_portfolio import NumericalTokens


SIDES, CHALLENGE, HORIZON, REMAP = 3, 6, 7, 2
ACTIONS = tuple(range(CHALLENGE + 1))


@cache
def game():
    import pyspiel

    return pyspiel.load_game("liars_dice", {"dice_sides": SIDES, "numdice": 1})


@cache
def initial(own, other):
    return game().new_initial_state().child(own).child(other)


def opponent_weights(state, regime):
    legal = state.legal_actions()
    if regime != "dynamics":
        return tuple((action, 1 / len(legal)) for action in legal)
    die = state.history()[1]
    weights = tuple(2 if action == CHALLENGE else 4 if action % SIDES == die else 1 for action in legal)
    total = sum(weights)
    return tuple((action, weight / total) for action, weight in zip(legal, weights, strict=True))


def won(state, regime):
    history = state.history()[2:]
    return state.returns()[0] > 0 and (regime != "objective" or (len(history) % 2 == 1 and history[-1] == CHALLENGE))


class LiarsDice:
    actions = ACTIONS

    def __init__(self, rng, spec):
        self.rng, self.floor = rng, spec.baseline
        self.encoder = NumericalTokens(np.full(HORIZON, -np.inf), np.full(HORIZON, np.inf))

    def read(self, regime):
        masked = regime == "observation"
        history = self.state.history()[2:]
        field = np.full(HORIZON, -1.)
        field[0] = -1 if masked else self.state.history()[0]
        field[1:1 + min(len(history), HORIZON - 1)] = history[:HORIZON - 1]
        return self.encoder.read(field, revision=masked)

    def reset(self, regime, active):
        self.state = initial(self.rng.randrange(SIDES), self.rng.randrange(SIDES))
        self.encoder.reset()
        return self.read(regime if active else "stationary")

    def step(self, command, regime, active):
        mode = regime if active else "stationary"
        action = (command + REMAP) % len(ACTIONS) if mode == "actions" else command
        failure = 0. if regime in OUTSIDE else self.floor
        if action not in self.state.legal_actions():
            return self.read(mode), failure, True
        self.state = self.state.child(action)
        if not self.state.is_terminal():
            actions, weights = zip(*opponent_weights(self.state, mode), strict=True)
            self.state = self.state.child(self.rng.choices(actions, weights)[0])
        done = self.state.is_terminal()
        return self.read(mode), (1. if won(self.state, mode) else failure) if done else 0., done

    def close(self):
        pass


@cache
def posterior(own, history, regime):
    if not history:
        rolls = tuple(range(SIDES)) if own is None else (own,)
        probability = 1 / (len(rolls) * SIDES)
        return tuple((initial(left, right), probability) for left in rolls for right in range(SIDES))
    states = posterior(own, history[:-1], regime)
    action = history[-1]
    weighted = []
    for state, probability in states:
        chance = dict(opponent_weights(state, regime)).get(action, 0.) if state.current_player() == 1 else 1.
        if chance > 0:
            weighted.append((state.child(action), probability * chance))
    total = sum(probability for _, probability in weighted)
    return tuple((state, probability / total) for state, probability in weighted)


@cache
def optimum(own, history, regime):
    states = posterior(own, history, regime)
    first = states[0][0]
    if first.is_terminal():
        return sum(probability * won(state, regime) for state, probability in states), None
    if first.current_player() == 1:
        probabilities = defaultdict(float)
        for state, mass in states:
            for action, probability in opponent_weights(state, regime):
                probabilities[action] += mass * probability
        return sum(p * optimum(own, (*history, action), regime)[0] for action, p in probabilities.items()), None
    return max((optimum(own, (*history, action), regime)[0], action) for action in first.legal_actions())


def exact_payout(regime, floor):
    rolls = (None,) if regime == "observation" else tuple(range(SIDES))
    probability = sum(optimum(roll, (), regime)[0] for roll in rolls) / len(rolls)
    return floor + (1 - floor) * probability


class DiceWitness:
    def __init__(self, task, regime):
        self.task, self.regime = task, regime

    def action(self):
        first, _, *history = self.task.state.history()
        visible = None if self.regime == "observation" else first
        _, action = optimum(visible, tuple(history), self.regime)
        return (action - REMAP) % len(ACTIONS) if self.regime == "actions" else action
