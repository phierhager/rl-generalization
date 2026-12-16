"""Learn feedback from terminal returns and protected public transitions."""

from dataclasses import dataclass
from hashlib import sha256
import json

import numpy as np

from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.interventional_motion import Uniform
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.transport_learner import CheckedTrials


TAG = 'protected_transition_credit'
TABULAR, SHARED, LOCALIZED = 'tabular_contrast', 'transition_shared', 'transition_localized'
ARMS = TABULAR, SHARED, LOCALIZED
RESETS, MAX_STATES, EMBEDDING = 112, 384, 8
MIN_PAIR, MIN_FOLD = 5, 4
MIN_REPEATS, RESET_TV = 3, .30
RIDGE = .25


@dataclass(frozen=True)
class Experience:
    labels: tuple
    commands: tuple
    states: np.ndarray
    actions: np.ndarray
    gains: np.ndarray


class Feedback:
    guards, table = {}, {}

    def __init__(self, reference, labels, policy, evidence):
        self.reference, self.fallback = reference, reference.fallback
        self.representation, self.evidence = self, evidence
        self.locations = {label: index for index, label in enumerate(labels)}
        self.policy = policy

    def start(self, observation):
        public = observation[0] if self.evidence else observation
        return 0, self.locations.get(public), self.reference.representation.start(public)

    def advance(self, state, action, observation):
        age, _, context = state
        public = observation[0] if self.evidence else observation
        return age + 1, self.locations.get(public), self.reference.representation.advance(context, action, public)

    def action(self, state, remaining, abort=False):
        if abort:
            return self.fallback
        age, token, context = state
        if token is not None:
            command = self.policy[min(age, len(self.policy) - 1)][token]
            if command is not None:
                return command
        return self.reference.action(context, remaining)


def restore(reference, _horizon, rules, *, evidence=False):
    (tag, _, labels, policy), _ = rules[0]
    if tag != TAG:
        raise ValueError('transition feedback requires its own frozen rules')
    return DeadlineController(Feedback(reference, labels, policy, evidence))


def encode(mode, labels, commands, choices):
    policy = tuple(tuple(commands[index] if index >= 0 else None for index in row) for row in choices)
    return (((TAG, mode, labels, policy), ()),)


def collect(world, reference, seed, floor, score, deadline):
    capability = world.pressure_capability()
    if capability is None or not world.interface.can_preserve_retreat:
        return None, dict(status='unsupported', receipts=())
    commands = tuple(sorted(set(capability.allowed_commands) - {reference.fallback}))
    budget = (world.interface.horizon + 1) * RESETS
    if len(commands) < 2 or world.spent + budget > deadline:
        return None, dict(status='fit_budget', receipts=())

    start = world.spent
    reader = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
    logger = DeadlineController(Uniform(commands, reference.fallback, f'transition-credit:{seed}'))
    ordinary, receipts, records = capability.catalogue.ordinary, [], []
    status = 'collected'
    for _ in range(RESETS):
        episode, reward, charge, valid = authenticated_reset(world, reader, logger, ordinary, floor, score)
        receipts.append((reward, charge, valid))
        if not valid or reward < floor:
            status = 'invalid_receipt' if not valid else 'ordinary_loss'
            break
        states = (episode.observation[0], *(outcome.observation[0] for _, _, outcome in episode.trace))
        actions = tuple(action for _, action, _ in episode.trace)
        if any(type(token) is not int for token in states) or not set(actions) <= set(commands) or not actions:
            status = 'unsupported_observation_or_command'
            break
        records.append((states, actions, reward - floor))
    if world.spent - start != sum(charge for _, charge, _ in receipts):
        raise ValueError('every transition discovery reset must be charged')

    fingerprint = sha256(json.dumps(records, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    proof = dict(status=status, receipts=tuple(receipts), fingerprint=fingerprint, visits=sum(len(row[1]) for row in records))
    if status != 'collected' or len({len(row[1]) for row in records}) != 1:
        return None, dict(proof, status=status if status != 'collected' else 'variable_length')
    labels, states = np.unique([row[0] for row in records], return_inverse=True)
    if not 1 < len(labels) <= MAX_STATES:
        return None, dict(proof, status='state_count', states=len(labels))
    actions = np.searchsorted(commands, [row[1] for row in records])
    return Experience(tuple(map(int, labels)), commands, states.reshape(len(records), -1), actions,
                      np.array([row[2] for row in records])), dict(proof, states=len(labels))


def counts(experience, episodes=slice(None), steps=slice(None)):
    size, commands = len(experience.labels), len(experience.commands)
    observed = np.zeros((size, commands, size), dtype=np.int64)
    locations = (experience.states[episodes, :-1][:, steps], experience.actions[episodes, :][:, steps],
                 experience.states[episodes, 1:][:, steps])
    np.add.at(observed, tuple(values.ravel() for values in locations), 1)
    return observed


def dividing_steps(experience):
    """Require a repeatable drop in one-step predictability at the same episode time."""
    divides = []
    for side in (0, 1):
        fit, check = slice(side, None, 2), slice(1 - side, None, 2)
        empirical = counts(experience, fit)
        size, peak = empirical.sum(axis=2), empirical.max(axis=2)
        confident = (size >= MIN_FOLD) & (peak >= .65 * size)
        keys = experience.states[check, :-1], experience.actions[check, :]
        eligible = confident[keys]
        tested = eligible.sum(axis=0)
        correct = (eligible & (empirical.argmax(axis=2)[keys] == experience.states[check, 1:])).sum(axis=0)
        coverage = tested >= len(experience.states[check]) / 2
        if not np.any(coverage):
            return ()
        agreement = correct / np.maximum(1, tested)
        normal = np.median(agreement[coverage])
        divides.append(set(map(int, np.flatnonzero(coverage & (agreement <= .40) & (agreement <= normal - .35)))))
    length = experience.actions.shape[1]
    internal = sorted((divides[0] & divides[1]) - {length - 1})
    if len(internal) < MIN_REPEATS:
        return ()
    period = internal[0] + 1
    expected = list(range(period - 1, length - 1, period))
    if internal != expected:
        return ()
    for side in (0, 1):
        rows = experience.states[side::2]
        starts = np.bincount(rows[:, 0], minlength=len(experience.labels)) / len(rows)
        samples = rows[:, np.asarray(internal) + 1].ravel()
        after = np.bincount(samples, minlength=len(experience.labels)) / len(samples)
        if np.abs(after - starts).sum() / 2 > RESET_TV:
            return ()
    # The last observed step earns completion credit only at the inferred cadence.
    return tuple(range(period - 1, length, period))


def embedding(observed):
    adjacent = observed.sum(axis=1).astype(float)
    symmetric = adjacent + adjacent.T
    degree = symmetric.sum(axis=1)
    normalizer = 1. / np.sqrt(np.maximum(1., degree))
    symmetric *= normalizer[:, None] * normalizer[None, :]
    _, directions = np.linalg.eigh(symmetric)
    width = min(EMBEDDING, len(degree) - 1)
    coordinates = directions[:, -width-1:-1] * (normalizer * np.sqrt(degree.sum()))[:, None]
    return np.column_stack((np.ones(len(degree)), coordinates))


def regression(features, returns):
    centered = features - features.mean(axis=0)
    target = returns - returns.mean()
    if centered.shape[1] > centered.shape[0]:
        gram = centered @ centered.T
        gram.flat[::len(gram) + 1] += RIDGE
        return centered.T @ np.linalg.solve(gram, target)
    gram = centered.T @ centered
    gram.flat[::len(gram) + 1] += RIDGE
    return np.linalg.solve(gram, centered.T @ target)


def greedy(values, supported):
    choices = np.where(supported, values, -np.inf).argmax(axis=1)
    return np.where(supported.any(axis=1), choices, -1)


def action_contrast(experience, observed, features):
    n, size, actions = len(experience.states), len(experience.labels), len(experience.commands)
    visits = np.zeros((n, size, actions))
    np.add.at(visits, (np.arange(n)[:, None], experience.states[:, :-1], experience.actions), 1)
    centered = visits - visits.mean(axis=2, keepdims=True)
    design = (centered.transpose(0, 2, 1) @ features).reshape(n, -1)
    reward = features @ regression(design, experience.gains).reshape(actions, -1).T
    return greedy(reward, observed.sum(axis=2) >= MIN_PAIR)[None, :]


def renewal_policy(experience, boundaries):
    steady = np.ones(experience.actions.shape[1], dtype=bool)
    steady[list(boundaries)] = False
    observed = counts(experience, steps=steady)
    visits = observed.sum(axis=2)
    kernel = observed / np.maximum(1, visits)[:, :, None]
    location = experience.states[:, list(boundaries)], experience.actions[:, list(boundaries)]
    features = kernel[location].sum(axis=1)
    reward = regression(features, experience.gains)
    if not np.any(reward):
        return None

    supported = visits >= MIN_PAIR
    policy = np.full((steady.size, len(reward)), -1, dtype=int)
    for time in reversed(range(boundaries[-1] + 1)):
        if not steady[time]:
            future = reward
        values = kernel @ future
        policy[time] = greedy(values, supported)
        indices = np.maximum(0, policy[time])
        future = np.where(policy[time] >= 0, values[np.arange(len(reward)), indices], 0.)
    return policy


def fit(experience):
    if experience is None:
        return dict.fromkeys(ARMS, ()), ()
    boundaries = dividing_steps(experience)
    if np.ptp(experience.gains) <= 1e-12:
        return dict.fromkeys(ARMS, ()), boundaries
    observed = counts(experience)
    tabular = action_contrast(experience, observed, np.eye(len(experience.labels)))
    shared = action_contrast(experience, observed, embedding(observed))
    local = renewal_policy(experience, boundaries) if boundaries else None
    policies = tabular, shared, shared if local is None else local
    rules = {arm: encode(arm, experience.labels, experience.commands, policy)
             for arm, policy in zip(ARMS, policies, strict=True)}
    return rules, boundaries
