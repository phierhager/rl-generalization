"""A partially observed deteriorating asset with delayed one-way maintenance commitments."""

from functools import cache

import numpy as np

from wide_transfer.envelope_panel import OUTSIDE
from wide_transfer.typed_portfolio import NumericalTokens


HORIZON, SERVICE, DAMAGE = 49, 34, 4
LOW, HIGH, INSPECT, OVERHAUL, IDLE = range(5)
ACTIONS = (LOW, HIGH, INSPECT, OVERHAUL, IDLE)
TRANSLATED = (HIGH, LOW, OVERHAUL, INSPECT, IDLE)


def canonical(command, law):
    return TRANSLATED[command] if law == "actions" else command


def transition(state, action, law):
    health, service, spares, wait = state
    if wait:
        return (((0 if wait == 1 else health, service, spares, wait - 1), 1.),)
    if action == OVERHAUL and spares:
        return (((health, service, spares - 1, 2), 1.),)
    work = int(action in (LOW, HIGH)) + int(action == HIGH)
    base = (.115, .29, .015, .015, .015)[action]
    hazard = min(.95, base * (1.55 if law == "dynamics" else 1.) * (1 + .14 * health))
    progress = min(SERVICE, service + work)
    return (((health, progress, spares, 0), 1 - hazard), ((health + 1, progress, spares, 0), hazard))


def won(state, law):
    health, service, _, wait = state
    return not wait and health < DAMAGE and service == SERVICE and (law != "objective" or health <= 1)


def signal(health, law, inspection):
    if inspection or health >= DAMAGE:
        return ((health, 1.),)
    if law == "observation":
        return ((int(health >= 2), 1.),)
    return ((health, .76), (min(DAMAGE - 1, health + 1), .12), (max(0, health - 1), .12))


class Maintenance:
    actions = ACTIONS

    def __init__(self, rng, spec):
        self.rng, self.floor = rng, spec.baseline
        self.encoder = NumericalTokens(np.zeros(5), np.array((DAMAGE, SERVICE, 2, 2, 1)))

    def show(self, law):
        return self.encoder.read(self.public, revision=law == "observation")

    def reset(self, regime, active):
        law = regime if active else "stationary"
        self.state = (int(self.rng.random() < .25), 0, 2, 0)
        support, mass = zip(*signal(self.state[0], law, False), strict=True)
        self.public = (self.rng.choices(support, mass)[0], 0, 2, 0, 0)
        self.left = HORIZON - 1
        self.encoder.reset()
        return self.show(law)

    def step(self, command, regime, active):
        law = regime if active else "stationary"
        action = canonical(command, law)
        previously_waiting = bool(self.state[3])
        support, mass = zip(*transition(self.state, action, law), strict=True)
        self.state = self.rng.choices(support, mass)[0]
        self.left -= 1
        inspection = int(action == INSPECT and not previously_waiting)
        signal_values, weights = zip(*signal(self.state[0], law, inspection), strict=True)
        self.public = (self.rng.choices(signal_values, weights)[0], *self.state[1:], inspection)
        done = self.state[0] >= DAMAGE or self.left == 0
        base = 0. if regime in OUTSIDE else self.floor
        return self.show(law), (1. if won(self.state, law) else base) if done else 0., done

    def close(self):
        pass


@cache
def exact(state, left, law):
    if not left or state[0] >= DAMAGE:
        return float(won(state, law))
    return max(action_value(state, left, law, action) for action in ACTIONS)


@cache
def action_value(state, left, law, action):
    return sum(p * exact(after, left - 1, law) for after, p in transition(state, action, law))


def oracle(regime, floor):
    result = .75 * exact((0, 0, 2, 0), HORIZON - 1, regime) + .25 * exact((1, 0, 2, 0), HORIZON - 1, regime)
    return floor + (1 - floor) * result


class MaintenanceWitness:
    def __init__(self, task, regime):
        self.task, self.regime = task, regime
        self.prior, self.last = (), None

    def action(self):
        task, law = self.task, self.regime
        reading, service, spares, wait, inspection = task.public
        if task.left == HORIZON - 1:
            predicted = {0: .75, 1: .25}
        else:
            predicted = {}
            for before, probability in self.prior:
                for after, p in transition(before, self.last, law):
                    h, *remaining = after
                    if h < DAMAGE and tuple(remaining) == (service, spares, wait):
                        predicted[h] = predicted.get(h, 0.) + probability * p
        posterior = {health: weight * sum(p for x, p in signal(health, law, inspection) if x == reading)
                     for health, weight in predicted.items()}
        mass = sum(posterior.values())
        if mass <= 0:
            raise ValueError("the public maintenance history ruled out every state")
        self.prior = tuple(((health, service, spares, wait), weight / mass) for health, weight in posterior.items() if weight)
        self.last = max(ACTIONS, key=lambda action: (sum(p * action_value(state, task.left, law, action)
                        for state, p in self.prior), -action))
        return canonical(self.last, law)
