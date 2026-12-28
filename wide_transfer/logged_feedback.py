"""Compose a fixed feedback policy from successful public trajectories."""

from dataclasses import dataclass
from math import sqrt

import numpy as np
from scipy.linalg import solve
from scipy.spatial import cKDTree

from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.public_readout_development import PublicVector


MEMORY = .75
FEATURES = 192
PENALTY = .003
NEIGHBORS = 5


@dataclass(eq=False)
class Readout:
    public: np.ndarray
    memory: np.ndarray
    action: int


class History:
    def __init__(self, actions):
        self.indices = {action: index for index, action in enumerate(actions)}

    def start(self, observation):
        if not isinstance(observation, PublicVector):
            raise ValueError("a feedback policy needs its public numerical readout")
        return Readout(observation.public, observation.public[:len(observation.public) // 2], -1)

    def advance(self, history, action, observation):
        current = self.start(observation)
        current.memory = MEMORY * history.memory + (1 - MEMORY) * current.memory
        current.action = self.indices.get(action, -1)
        return current

    def features(self, history):
        recent = history.public[:len(history.memory)]
        previous_command = np.zeros(len(self.indices))
        if history.action >= 0:
            previous_command[history.action] = 1.
        return np.r_[history.public, recent - history.memory, previous_command]


class PublicHistories:
    def __contains__(self, context):
        return isinstance(context, Readout)


class Feedback:
    def __init__(self, actions, fallback, representation, head, center, scale):
        self.actions, self.fallback = actions, fallback
        self.representation, self.head = representation, head
        self.center, self.scale = center, scale
        self.guards, self.table = {}, PublicHistories()

    def action(self, context, remaining, abort=False):
        if abort:
            return self.fallback
        encoded = np.clip((self.representation.features(context) - self.center) / self.scale, -6., 6.)
        return self.actions[int(self.head(encoded).argmax())]


class NeighborVotes:
    def __init__(self, observations, labels, episodes, count):
        self.lookup = cKDTree(observations)
        self.labels, self.episodes, self.count = labels, episodes, count

    def __call__(self, context):
        distances, neighbors = self.lookup.query(context, k=min(NEIGHBORS * 8, len(self.labels)))
        scores, seen = np.zeros(self.count), set()
        for distance, index in zip(np.atleast_1d(distances), np.atleast_1d(neighbors), strict=True):
            group = self.episodes[index]
            if group not in seen:
                scores[self.labels[index]] += 1 / (1 + distance)
                seen.add(group)
            if len(seen) == NEIGHBORS:
                break
        return scores


class KernelScores:
    def __init__(self, observations, labels, weights, count, seed):
        rng = np.random.default_rng(seed)
        a, b = rng.integers(len(observations), size=(2, 256))
        scale = max(1., float(np.median(np.linalg.norm(observations[a] - observations[b], axis=1))))
        self.waves = rng.standard_normal((observations.shape[1], FEATURES)) / scale
        self.phase = rng.uniform(0., 2 * np.pi, FEATURES)
        fit = self.design(observations)
        normal = fit.T @ (fit * weights[:, None])
        normal.flat[::len(normal) + 1] += PENALTY
        targets = np.eye(count)[labels]
        self.coefficients = solve(normal, fit.T @ (targets * weights[:, None]), assume_a="pos")
        self.observed = np.bincount(labels, minlength=count) > 0

    def design(self, observations):
        shape = observations.shape[:-1] + (1,)
        linear = observations / sqrt(observations.shape[-1])
        nonlinear = sqrt(2 / FEATURES) * np.cos(observations @ self.waves + self.phase)
        return np.concatenate((np.ones(shape), linear, nonlinear), axis=-1)

    def __call__(self, context):
        return np.where(self.observed, self.design(context) @ self.coefficients, -np.inf)


def examples(trials, representation, floor):
    states, labels, episodes, weights = [], [], [], []
    for group, trial in enumerate(trials):
        if trial.returned <= floor:
            continue
        context = representation.start(trial.observation)
        weight = (trial.returned - floor) / len(trial.trace)
        for _, action, result in trial.trace:
            if action in representation.indices:
                states.append(representation.features(context))
                labels.append(representation.indices[action])
                episodes.append(group)
                weights.append(weight)
            context = representation.advance(context, action, result.observation)
    return np.asarray(states), np.asarray(labels, dtype=int), np.asarray(episodes), np.asarray(weights)


def fit(trials, interface, method, seed):
    actions = tuple(sorted((set(interface.deployment) & set(interface.protected)) - {interface.fallback}))
    representation = History(actions)
    observations, labels, episodes, weights = examples(trials, representation, interface.fixed_retreat)
    count = len(observations)
    if count == 0:
        return None, 0
    center = np.mean(observations, axis=0)
    scale = np.maximum(.025, np.std(observations, axis=0))
    observations = np.clip((observations - center) / scale, -6., 6.)
    if method == "kernel":
        head = KernelScores(observations, labels, weights / weights.sum(), len(actions), seed)
    elif method == "neighbors":
        head = NeighborVotes(observations, labels, episodes, len(actions))
    else:
        raise ValueError("unknown feedback model")
    return DeadlineController(Feedback(actions, interface.fallback, representation, head, center, scale)), count
