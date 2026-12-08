"""Fit and check local feedback without a task-specific readout or cost."""

from itertools import product
from math import ceil
from random import Random
from statistics import mean

import numpy as np

from wide_transfer.action_geometry_development import ridge
from wide_transfer.core import episode
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.history_span_feedback_development import History, HistoryFeedback, collect_history, fit_input, forecast_current
from wide_transfer.public_feedback_windows_development import AGES, EFFORT, REPRESENTATIONS, directions
from wide_transfer.public_readout_development import PublicVector
from wide_transfer.public_response_policy import RecordedResponse
from wide_transfer.span_checked_feedback_development import CircularReadout, LocalFit, Readout
from wide_transfer.spatial_fit import ContextPulse
from wide_transfer.transport_learner import EnvelopeBreach


def command_geometry(groups, action_count):
    states = np.concatenate([group[0][group[5] == 0] for group in groups])
    if not len(states) or not np.isfinite(states).all():
        return None
    low, center, high = np.quantile(states, (.1, .5, .9), axis=0)
    scale = np.maximum(high - low, .025)
    effects = []
    for cohort in (groups[:2], groups[2:]):
        first, _, _, commands, following, ages = (np.concatenate(columns) for columns in zip(*cohort, strict=True))
        first, commands, following = first[ages == 0], commands[ages == 0], following[ages == 0]
        labels = commands[:, None] == np.arange(action_count)
        if (labels.sum(axis=0) < 3).any() or not np.isfinite(first).all() or not np.isfinite(following).all():
            return None
        inputs = np.column_stack(((first - center) / scale, labels))
        effect = ridge(inputs, (following - first) / scale, .1)[-action_count:]
        effects.append(effect - effect.mean(axis=0))
    energy = float(np.prod([np.linalg.norm(value) for value in effects]))
    if energy < 1e-10 or float(np.sum(effects[0] * effects[1])) < .85 * energy:
        return None
    average = (effects[0] + effects[1]) / 2
    _, singular, directions_ = np.linalg.svd(average, full_matrices=False)
    explained = np.cumsum(singular**2) / np.square(singular).sum()
    width = min(3, int(np.searchsorted(explained, .85)) + 1)
    if explained[width - 1] < .70:
        return None
    coordinates = average @ directions_[:width].T
    return coordinates / np.maximum(np.max(np.abs(coordinates), axis=0), 1e-8)


class ResponseCost:
    def __init__(self, circular, readout, width):
        self.circular, self.readout, self.width = circular, readout, width

    def __call__(self, observation):
        state = self.readout.encode(self.circular.encode(observation.public[:self.width]))
        return float(state @ self.readout.cost @ state)


def candidates(trials, interface, actions):
    sizes = {len(trial.observation.public) for trial in trials if isinstance(trial.observation, PublicVector)}
    if len(sizes) != 1:
        return {}, None
    size = sizes.pop()
    if not 2 <= size <= 64 or size % 2:
        return {}, None
    width = size // 2
    groups = collect_history(trials, actions, width)
    if not groups or not all(np.isfinite(values).all() for group in groups for values in group):
        return {}, None
    groups = [tuple(values[group[-1] < max(AGES)] for values in group) for group in groups]
    if min(len(group[0]) for group in groups) < 64:
        return {}, None
    commands = command_geometry(groups, len(actions))
    if commands is None:
        return {}, None
    raw = np.vstack([group[0] for group in groups[:2]])
    resets = np.asarray([trial.observation.public[:width] for trial in trials if isinstance(trial.observation, PublicVector)])
    if len(resets) < 32 or not np.isfinite(raw).all() or not np.isfinite(resets).all():
        return {}, None
    circular = CircularReadout(raw, groups[2][0], resets)
    common = Readout(circular.encode(raw), circular.encode(resets), .005)
    if not common.basis.shape[1]:
        return {}, None
    bank = {}
    for name in REPRESENTATIONS:
        transform = History(name, circular, commands)
        encoded = fit_input(groups, transform)
        readout = Readout(np.vstack([group[0] for group in encoded[:2]]), transform.encode(resets, resets, -1), .005)
        if not readout.basis.shape[1]:
            continue
        coordinates = len(transform.positions(resets[0]))
        for age in AGES:
            try:
                model = LocalFit(encoded, readout, commands, age)
                error = forecast_current(model, encoded[-1], coordinates)
                if error is None or not np.isfinite(error) or error >= 1.:
                    continue
                feedback = HistoryFeedback(model, transform, actions, interface.fallback, EFFORT)
                if not directions(model, feedback, encoded[:2]):
                    continue
            except (ValueError, np.linalg.LinAlgError):
                continue
            bank[f"public_response_{name}_{age}"] = DeadlineController(RecordedResponse.capture(feedback)), error
    return bank, ResponseCost(circular, common, width)


def balanced_probes(world, actions, seed, end):
    """Expose every command in every fold before its two randomized continuations."""
    horizon, fallback = world.interface.horizon, world.interface.fallback
    folds, depth = 4, 3
    rounds = (end - world.spent) // (folds * len(actions) * (depth + 2))
    if rounds < max(3, ceil(64 / (depth * len(actions)))):
        return ()
    rng = Random(f"public-response-probes:{seed}")
    probes = []
    for _ in range(rounds):
        groups = [rng.sample(actions, len(actions)) for _ in range(folds)]
        for commands in zip(*groups, strict=True):
            for first in commands:
                prefix = (first, *rng.choices(actions, k=depth - 1))
                probes.append(episode(world, end, ContextPulse(prefix, horizon, fallback)))
    return probes


def short_check(world, policy, cost, depth):
    interface = world.interface
    observation = world.reset()
    if not isinstance(observation, PublicVector):
        world.step(interface.fallback)
        world.truncate()
        return None
    context = policy.representation.start(observation)
    initial = cost(observation)
    integrated = 0.
    for i in range(depth):
        command = policy.action(context, interface.horizon - i)
        action, outcome = world.step(command)
        context = policy.representation.advance(context, action, outcome.observation)
        if action != interface.fallback and isinstance(outcome.observation, PublicVector):
            observation = outcome.observation
            integrated += cost(observation)
        if outcome.done:
            break
    if outcome.done and outcome.reward < interface.fixed_retreat:
        world.truncate()
        raise EnvelopeBreach
    failed = outcome.done and outcome.reward <= interface.fixed_retreat
    if not outcome.done:
        world.step(interface.fallback)
    world.truncate()
    return failed, cost(observation) + integrated / (i + 1), initial


def select_response(world, bank, cost, end):
    if not bank:
        return ()
    depth = min(12, world.interface.horizon - 1)
    count = (end - world.spent) // ((depth + 2) * len(bank))
    if count < 4:
        return ()
    results = {name: [] for name in bank}
    for _, name in product(range(min(count, 16)), bank):
        row = short_check(world, bank[name][0], cost, depth)
        if row is not None:
            results[name].append(row)

    def rank(name):
        failed, loss, initial = zip(*results[name])
        return mean(failed), mean(loss) / max(mean(initial), 1e-12), bank[name][1]

    return tuple(sorted((name for name in bank if len(results[name]) >= 4), key=rank)[:2])
