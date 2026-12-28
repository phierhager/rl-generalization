"""Shape a continuous stochastic reaction–diffusion field through three ports."""

import numpy as np

from wide_transfer.envelope_panel import OUTSIDE
from wide_transfer.typed_portfolio import NumericalTokens


HORIZON, SITES, DWELL = 57, 9, 14
MISSING = (1, 4, 7)
PHASE = np.arange(SITES) * (2 * np.pi / SITES)
MODES = np.array([np.ones(SITES), np.sin(PHASE), np.cos(PHASE), np.sin(2 * PHASE), np.cos(2 * PHASE)])
TARGET = .30 * np.cos(PHASE) + .16 * np.sin(2 * PHASE)
ALTERNATE = -.28 * np.sin(PHASE) + .19 * np.cos(2 * PHASE)
PORT = np.asarray((.24, .095, .025, 0., 0., 0., 0., .025, .095))
SOURCES = np.array([np.zeros(SITES), *(np.roll(PORT, index) for index in (0, 3, 6)),
                    *(-np.roll(PORT, index) for index in (0, 3, 6))])
ALTERED_SOURCES = .72 * SOURCES + .28 * np.roll(SOURCES, 1, axis=1)


def directions(law):
    return ALTERED_SOURCES if law == "dynamics" else SOURCES


def target(law):
    return ALTERNATE if law == "objective" else TARGET


def advance(state, command, law):
    diffusion, flow = (.25, -.12) if law == "dynamics" else (.16, .085)
    left, right = np.roll(state, 1, axis=-1), np.roll(state, -1, axis=-1)
    mixing = diffusion * (left + right - 2 * state) + flow * (left - right)
    return .983 * state + mixing + .045 * state * (1 - state**2) + command


class Field:
    actions = tuple(range(len(SOURCES)))

    def __init__(self, rng, spec):
        self.rng, self.floor = rng, spec.baseline
        self.encoder = NumericalTokens((-1.6,) * SITES, (1.6,) * SITES)

    def observe(self, law):
        reading = self.field.copy()
        mask = law == "observation"
        if mask:
            reading[list(MISSING)] = 0.
        self.public = reading
        return self.encoder.read(reading, revision=mask)

    def reset(self, regime, active):
        self.encoder.reset()
        self.stream = np.random.default_rng(self.rng.getrandbits(64))
        self.elapsed, self.errors = 0, []
        amplitudes = self.stream.uniform(-.42, .42, size=len(MODES))
        self.field = amplitudes @ MODES
        self.noise = self.stream.uniform(-.025, .025, size=SITES)
        return self.observe(regime if active else "stationary")

    def step(self, command, regime, active):
        law = regime if active else "stationary"
        if law == "actions":
            command = (command + 3) % len(self.actions)
        self.noise = .72 * self.noise + self.stream.uniform(-.025, .025, size=SITES)
        self.field = advance(self.field, directions(law)[command], law) + self.noise
        self.elapsed += 1
        error = self.field - target(law)
        self.errors.append(float(error @ error / SITES))
        observation = self.observe(law)
        floor = 0. if regime in OUTSIDE else self.floor
        if np.max(np.abs(self.field)) > 1.65:
            return observation, floor, True
        if self.elapsed == HORIZON - 1:
            rms = float(np.sqrt(np.mean(self.errors[-DWELL:])))
            gain = float(np.clip((.31 - rms) / .25, 0., 1.))
            return observation, floor + (1. - floor) * gain, True
        return observation, 0., False

    def close(self):
        pass


class FieldWitness:
    def __init__(self, task, law):
        self.task, self.law = task, law
        self.prior = None

    def action(self):
        state, desired = self.task.public.copy(), target(self.law)
        if self.law == "observation":
            for index in MISSING:
                neighbors = .5 * (state[index - 1] + state[(index + 1) % SITES])
                state[index] = neighbors if self.prior is None else .72 * self.prior[index] + .28 * neighbors
        commands = directions(self.law)
        one = advance(state, commands, self.law)
        two = advance(one[:, None, :], commands, self.law)
        costs = np.square(one - desired).sum(axis=-1) + .85 * np.square(two - desired).sum(axis=-1).min(axis=-1)
        selected = int(np.argmin(costs))
        self.prior = one[selected]
        return (selected - 3) % len(commands) if self.law == "actions" else selected
