"""Offline fitting and policy scoring. This module has no evaluator interface."""

import math
from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.spatial.distance import cdist

from frontier import ALPHA, MIN_GAIN
from .benchmarks import BRANCH_ALLOWANCE, BRANCH_GRID, BRANCH_TERMINAL, branch_transition, random_stream


METHODS = ("behavior_cloning", "support_fitted_q", "pessimistic_fitted_q", "nominal_search",
           "joint", "joint_spaced")
BUDGETS = (0.0, 0.10, 0.25, 0.50, 0.75, 1.0)
SEARCH_BUDGETS = (1, 8, 32)
RARE_RATE = 0.05


@dataclass(frozen=True)
class Encoding:
    centers: np.ndarray
    location: np.ndarray
    scale: np.ndarray
    actions: np.ndarray
    rare: np.ndarray

    def states(self, observations):
        shape = observations.shape[:-1]
        normalized = (observations.reshape(-1, observations.shape[-1]) - self.location) / self.scale
        return cdist(normalized, self.centers, "sqeuclidean").argmin(axis=1).reshape(shape)

    def action_ids(self, actions):
        return np.abs(np.asarray(actions)[..., None] - self.actions).argmin(axis=-1)

    def state(self, observation):
        difference = (observation - self.location) / self.scale - self.centers
        return int(np.einsum("ij,ij->i", difference, difference).argmin())


@dataclass(frozen=True)
class Model:
    transitions: np.ndarray
    rewards: np.ndarray


@dataclass(frozen=True)
class Fit:
    encoding: Encoding
    behavior: np.ndarray
    terminal: np.ndarray
    initial: np.ndarray
    nominal: Model
    joint: tuple[Model, ...]
    bootstrap: tuple[Model, ...]
    fitted_reward: np.ndarray
    fitted_continuation: np.ndarray
    neighbors: np.ndarray
    count: np.ndarray
    policy_disagreement: float


def prototypes(points, size):
    unique = np.unique(points, axis=0)
    size = min(size, len(unique))
    index = np.sum(unique ** 2, axis=1).argmin()
    distances = np.full(len(unique), np.inf)
    centers = []
    for _ in range(size):
        centers.append(unique[index])
        current = np.sum((unique - unique[index]) ** 2, axis=1)
        distances = np.minimum(distances, current)
        index = distances.argmax()
    return np.array(centers)


def features(states, actions):
    columns = [np.ones(len(states)), actions, actions ** 2]
    columns.extend(states.T)
    columns.extend(states[:, i] * states[:, j]
                   for i in range(states.shape[1]) for j in range(i, states.shape[1]))
    columns.extend(states.T * actions)
    return np.column_stack(columns)


def ridge(design, targets):
    gram = design.T @ design
    gram.flat[:: len(gram) + 1] += 0.1
    return np.linalg.solve(gram, design.T @ targets)


def bootstrap_rows(log, rng):
    episodes, inverse = np.unique(log.episodes, return_inverse=True)
    weights = np.bincount(rng.integers(len(episodes), size=len(episodes)), minlength=len(episodes))
    return np.repeat(np.arange(len(inverse)), weights[inverse])


def bernoulli_interval(successes, count, max_count):
    if not count:
        return 0.0, 1.0
    # Union over four primitive/context streams and every possible stopping count.
    radius = math.sqrt(math.log(8 * max_count / ALPHA) / (2 * count))
    return max(0.0, successes / count - radius), min(1.0, successes / count + radius)


def branch_counts(log):
    trials = np.array([[np.sum((log.source == source) & (log.actions == action))
                        for action in (1, 2)] for source in (False, True)])
    successes = np.array([[np.sum((log.source == source) & (log.actions == action) & ~log.terminated)
                           for action in (1, 2)] for source in (False, True)])
    return successes, trials


def branch_point(log):
    successes, trials = branch_counts(log)
    # Pooled exact-transfer estimate, with a neutral point estimate where there is no evidence.
    estimate = (successes.sum(axis=0) + 1.0) / (trials.sum(axis=0) + 2.0)
    return Model(branch_transition(estimate), np.zeros((9, 3)))


def branch_models(log):
    successes, trials = branch_counts(log)
    choices = []
    for action in range(2):
        target, source = (bernoulli_interval(successes[context, action], trials[context, action],
                                             len(log.actions)) for context in range(2))
        low = max(target[0], source[0] - BRANCH_ALLOWANCE)
        high = min(target[1], source[1] + BRANCH_ALLOWANCE)
        choices.append(BRANCH_GRID[(low - 1e-12 <= BRANCH_GRID) & (BRANCH_GRID <= high + 1e-12)])
    return tuple(Model(branch_transition(parameters), np.zeros((9, 3)))
                 for parameters in product(*choices))


def learned_model(log, encoding, indices, perturbation=0.0):
    grid = encoding.centers[:-1]
    size = len(encoding.actions)
    observations = (log.states[indices] - encoding.location) / encoding.scale
    successors = (log.successors[indices] - encoding.location) / encoding.scale
    actions = log.actions[indices] / np.max(np.abs(encoding.actions))
    inputs = features(observations, actions)
    target = np.column_stack((successors - observations, log.rewards[indices], log.terminated[indices]))
    coefficients = ridge(inputs, target)
    repeated = np.repeat(grid, size, axis=0)
    flat_actions = np.tile(encoding.actions / np.max(np.abs(encoding.actions)), len(grid))
    predictions = features(repeated, flat_actions) @ coefficients
    # Perturb the actuator contribution coherently over every rollout step.
    reference = features(repeated, np.zeros(len(repeated))) @ coefficients
    predicted_states = repeated + predictions[:, :-2] + perturbation * (
        predictions[:, :-2] - reference[:, :-2]
    )
    residuals = successors - observations - inputs @ coefficients[:, :-2]
    residual_scale = np.quantile(residuals, (0.25, 0.75), axis=0)
    destinations = predicted_states[:, None, :] + np.vstack((np.zeros(grid.shape[1]), residual_scale))
    distances = cdist(destinations.reshape(-1, grid.shape[1]), grid, "sqeuclidean")
    nearest = distances.argmin(axis=1).reshape(len(repeated), 3)
    terminal = np.clip(predictions[:, -1], 0.0, 1.0)
    transitions = np.zeros((len(grid) + 1, size, len(grid) + 1))
    flat = transitions[:-1].reshape(-1, len(grid) + 1)
    for neighbor, weight in zip(nearest.T, (0.6, 0.2, 0.2), strict=True):
        flat[np.arange(len(repeated)), neighbor] += weight * (1.0 - terminal)
    flat[:, -1] = terminal
    transitions[-1, :, -1] = 1.0
    rewards = np.zeros((len(grid) + 1, size))
    rewards[:-1] = np.clip(predictions[:, -2], 0.0, 1.0).reshape(len(grid), size)
    return Model(transitions, rewards)


def fitted_q_operator(log, encoding, state_ids, action_ids):
    centers = encoding.centers
    n_actions = len(encoding.actions)
    action_scale = np.max(np.abs(encoding.actions))
    normalized_actions = encoding.actions / action_scale
    design = features(centers[state_ids], normalized_actions[action_ids])
    grid = features(np.repeat(centers, n_actions, axis=0), np.tile(normalized_actions, len(centers)))
    next_ids = encoding.states(log.successors)
    continuation = np.eye(len(centers))[next_ids] * ~log.terminated[:, None]
    targets = np.column_stack((log.rewards, continuation))
    operator = (grid @ ridge(design, targets)).reshape(len(centers), n_actions, -1)
    operator[-1] = 0.0
    return operator[..., 0], operator[..., 1:]


def fit_offline(family, dataset, seed):
    log = dataset.log
    branches = family == "branching"
    location = np.zeros(1) if branches else np.median(log.states, axis=0)
    scale = np.ones(1) if branches else np.maximum(np.std(log.states, axis=0), 0.02)
    if branches:
        centers = np.arange(9.0)[:, None]
    else:
        centers = prototypes((log.states - location) / scale, 24)
        centers = np.vstack((centers, np.full(centers.shape[1], 1e6)))
    grid_shape = len(centers), len(dataset.actions)
    encoding = Encoding(centers, location, scale, dataset.actions, np.ones(grid_shape, dtype=bool))
    state_ids = encoding.states(log.states)
    action_ids = encoding.action_ids(log.actions)
    target = ~log.source
    count = np.zeros(grid_shape, dtype=int)
    np.add.at(count, (state_ids[target], action_ids[target]), 1)
    if branches:
        local = count
        behavior = local.argmax(axis=1)
    else:
        states = (log.states[target] - location) / scale
        distance = cdist(centers, states, "sqeuclidean")
        neighbors = np.argsort(distance, axis=1, kind="stable")[:, :min(100, len(states))]
        actions = log.actions[target][neighbors]
        action_bins = encoding.action_ids(actions)
        local = np.stack([(action_bins == i).sum(axis=1) for i in range(grid_shape[1])], axis=-1)
        bc_coefficients = ridge(np.column_stack((np.ones(len(states)), states)), log.actions[target])
        behavior = encoding.action_ids(np.column_stack((np.ones(len(centers)), centers)) @ bc_coefficients)
    behavior[-1] = 0
    frequency = local / np.maximum(1, local.sum(axis=1, keepdims=True))
    rare = frequency < RARE_RATE
    rare[-1] = False
    encoding = Encoding(centers, location, scale, dataset.actions, rare)
    rng = random_stream(family, seed, "bootstrap")
    samples = [bootstrap_rows(log, rng) for _ in range(3)]
    if branches:
        nominal = branch_point(log)
        joint = branch_models(log)
        bootstrap = tuple(branch_point(log.select(indices)) for indices in samples)
        terminal = BRANCH_TERMINAL.copy()
    else:
        indices = np.arange(len(log.actions))
        nominal = learned_model(log, encoding, indices)
        bootstrap = tuple(learned_model(log, encoding, draw) for draw in samples)
        joint = (nominal, *bootstrap, learned_model(log, encoding, indices, -0.2),
                 learned_model(log, encoding, indices, 0.2))
        terminal = np.zeros(len(centers))
    initial = np.bincount(encoding.states(dataset.initial), minlength=len(centers)) / len(dataset.initial)
    fitted_reward, fitted_continuation = fitted_q_operator(log, encoding, state_ids, action_ids)
    votes = np.array([lookahead(model, behavior, terminal, 8, 8)[0][0] for model in bootstrap])
    disagreement = float(np.mean([np.mean((votes[i] != votes[j])[:-1])
                                  for i, j in ((0, 1), (0, 2), (1, 2))]))
    return Fit(encoding, behavior, terminal, initial, nominal, joint, bootstrap, fitted_reward,
               fitted_continuation, frequency, count, disagreement)


def lookahead(model, baseline, terminal, horizon, depth):
    """Use a fixed reference continuation after the model lookahead."""
    n_states = len(baseline)
    choices = np.arange(n_states)
    ref = np.zeros((horizon + 1, n_states))
    ref[-1] = terminal
    ref_transition = model.transitions[choices, baseline]
    ref_reward = model.rewards[choices, baseline] / horizon
    for time in reversed(range(horizon)):
        ref[time] = ref_reward + ref_transition @ ref[time + 1]
    values = ref.copy()
    for _ in range(depth):
        q = model.rewards[None] / horizon + np.einsum("saj,tj->tsa", model.transitions, values[1:])
        values[:-1] = q.max(axis=-1)
    proposal = q.argmax(axis=-1)
    advantage = q.max(axis=-1) - q[:, choices, baseline]
    return proposal, advantage


def fitted_q(fit, horizon, support_constrained):
    value = fit.terminal.copy()
    proposal = np.empty((horizon, len(value)), dtype=np.uint8)
    advantage = np.empty(proposal.shape)
    states = np.arange(len(value))
    if support_constrained:
        permitted = ~fit.encoding.rare.copy()
        permitted[states, fit.behavior] = True
        penalty = 0.0
    else:
        permitted = np.ones(fit.encoding.rare.shape, dtype=bool)
        penalty = 0.10 / np.sqrt(fit.count + 1) / horizon
    for time in reversed(range(horizon)):
        q = fit.fitted_reward / horizon + fit.fitted_continuation @ value - penalty
        q = np.clip(q, -1.0, 1.0)
        q[~permitted] = -np.inf
        proposal[time] = q.argmax(axis=-1)
        advantage[time] = q.max(axis=-1) - q[states, fit.behavior]
        value = q.max(axis=-1)
        value[-1] = 0.0
    return proposal, advantage


def candidate_tables(proposal, advantage, baseline, budget, seed, spaced):
    horizon, n_states = proposal.shape
    base = np.broadcast_to(baseline, (horizon, n_states))
    tables = np.repeat(base[None], 32, axis=0).astype(np.uint8)
    slots = int(np.floor(budget * horizon + 1e-12))
    if slots == 0:
        return tables
    margins = np.quantile(advantage[:, :-1], np.arange(32) / 32)
    for index, threshold in enumerate(margins):
        order = random_stream(seed, "slots", index, horizon).permutation(horizon)
        gap = (1, 3, 7)[index % 3] if spaced else 0
        allowed = []
        for time in order:
            if all(abs(time - prior) > gap for prior in allowed):
                allowed.append(time)
                if len(allowed) == slots:
                    break
        tables[index, allowed] = np.where(advantage[allowed] > threshold, proposal[allowed], base[allowed])
    return tables


def expected_returns(models, tables, terminal, initial, exposure=None):
    """Exact value within each supplied model, holding its parameters fixed over time."""
    if not models:
        return np.empty((0, len(tables)))
    transitions = np.stack([model.transitions for model in models])
    rewards = np.stack([model.rewards for model in models]) / tables.shape[1]
    shape = len(models), len(tables), len(initial)
    if exposure is not None:
        rewards = np.broadcast_to(exposure, rewards.shape)
    values = np.broadcast_to(terminal, shape).copy()
    model_ids = np.arange(len(models))[:, None, None]
    states = np.arange(len(initial))[None, None, :]
    for time in reversed(range(tables.shape[1])):
        actions = tables[None, :, time]
        submodel = transitions[model_ids, states, actions]
        values = rewards[model_ids, states, actions] + np.einsum("mbij,mbj->mbi", submodel, values)
    return values @ initial
