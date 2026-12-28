"""Propose transient capture states from independently checked local dynamics."""

from dataclasses import astuple
from itertools import product
from statistics import mean

import numpy as np

from wide_transfer import aggregate_fragment_credit as fragments
from wide_transfer import cyclic_motion as periods
from wide_transfer import event_segmented_feedback as events
from wide_transfer import evidence_selected_control as discovery
from wide_transfer import motion_target_geometry as geometry
from wide_transfer import packed_motion_recoding as packing
from wide_transfer import trailer_feedback_development as feedback


TAG = 'compiled_reachable_capture'
STEPS, TARGETS = 6, 16


class Reachability:
    def __init__(self, parameters):
        radix, seam, center, scale, fit, self.commands, start, _, *encoding = parameters
        self.chart = packing.Chart(radix, seam, packing.Affine(*encoding))
        self.center = np.asarray(center)
        self.scale = np.asarray(scale)
        self.start = np.asarray(start)
        drift = np.asarray(fit[:2])
        effects = np.asarray(fit[2:])
        self.powers, self.sequences, self.endings = {}, {}, {}
        for steps in range(1, STEPS + 1):
            sequences = np.asarray(tuple(product(range(len(effects)), repeat=steps)))
            displacement = np.zeros((len(sequences), 2))
            for chosen in sequences.T:
                displacement = displacement @ drift + effects[chosen]
            self.powers[steps] = np.linalg.matrix_power(drift, steps)
            self.sequences[steps] = sequences[:, 0]
            self.endings[steps] = displacement

    def decode(self, readings):
        return (self.chart.decode(np.asarray(readings)) - self.center) / self.scale

    def targets(self):
        endpoints = self.start @ self.powers[STEPS] + self.endings[STEPS]
        _, strengths, axes = np.linalg.svd(endpoints - endpoints.mean(axis=0), full_matrices=False)
        if len(strengths) != 2 or strengths[1] < max(.10, .16 * strengths[0]):
            return None
        metric = axes.T * (np.sqrt(len(endpoints)) / strengths)
        points = (endpoints - endpoints.mean(axis=0)) @ metric
        radial = np.linalg.norm(points, axis=1)
        included = radial <= np.quantile(radial, .94)
        pool, coordinates = endpoints[included], points[included]
        distances = np.full(len(pool), np.inf)
        index = int(np.argmin(radial[included]))
        chosen = []
        for _ in range(TARGETS):
            chosen.append(index)
            distances = np.minimum(distances, np.square(coordinates - coordinates[index]).sum(axis=1))
            index = int(np.argmax(distances))
            if distances[index] < .04:
                break
        if len(chosen) < 8:
            return None
        return pool[chosen], metric

    def action(self, state, target, remaining):
        forecast = state @ self.powers[remaining] + self.endings[remaining]
        selected = np.argmin(np.square(forecast - target).sum(axis=1))
        return self.commands[self.sequences[remaining][selected]]


class Controller(events.Controller):
    def __init__(self, reference, plan, parameters, bindings, targets, evidence, *, seed=None):
        super().__init__(reference, plan, parameters, bindings, evidence, seed=seed)
        self.reachability = Reachability(parameters)
        self.targets = np.asarray(targets)

    def select(self, reading):
        if self.random is not None and reading in self.plan.cues:
            self.assignments.append((reading, self.random.randrange(len(self.targets) + 1)))
            return self.assignments[-1][1]
        return self.choices.get(reading, 0)

    def action(self, context, remaining, abort=False):
        if abort:
            return self.fallback
        age, baseline, reading, choice = context
        if not choice or reading in (*self.plan.cues, self.plan.settled) or not 1 <= age <= STEPS + 1:
            return self.reference.action(baseline, remaining)
        state = self.reachability.decode(reading)
        if np.max(np.abs(state)) > 4.:
            return self.reference.action(baseline, remaining)
        target = self.targets[choice - 1]
        if age == STEPS + 1 or np.linalg.norm(state - target) <= .13:
            return self.plan.latch
        return self.reachability.action(state, target, STEPS + 1 - age)


def restore(reference, _horizon, rules, *, evidence=False):
    layout, parameters, bindings, targets = rules[0][0][2]
    controller = Controller(reference, periods.Calendar(*layout), parameters, bindings, targets, evidence)
    return discovery.base.DeadlineController(controller)


def credit_features(points, centers, metric):
    offsets = (points[..., None, :] - centers) @ metric
    return np.exp(-np.square(offsets).sum(axis=-1) / (2. * .60 ** 2))


def captured_features(trial, plan, reachability, targets, metric, *, capture_reader=None):
    words, commands = discovery.words_and_commands(trial, include_terminal=True)
    observations = np.zeros((len(plan.cues), len(targets)))
    episode, = events.segments(((words, commands),), plan.cues)
    for readings, actions in episode:
        if plan.latch in actions:
            capture = actions.index(plan.latch)
            word = readings[capture]
            if word not in (*plan.cues, plan.settled):
                coordinate = (reachability.decode(word) if capture_reader is None
                              else capture_reader(readings, actions, capture))
                if coordinate is not None:
                    observations[plan.cues.index(readings[0])] += credit_features(coordinate, targets, metric)
    return observations.flatten() / max(1, len(episode)), len(episode)


def collect(trials, plan, count, spatial, targets, metric, policies, *, capture_reader=None):
    records, returns = [], []
    for policy in policies:
        sample = trials.sample(policy, 'reachable_capture_credit')
        if sample is None:
            return None
        row, blocks = captured_features(sample[0], plan, spatial, targets, metric, capture_reader=capture_reader)
        if blocks != count:
            return None
        records.append(row)
        returns.append((sample[1] - trials.floor) / (1. - trials.floor))
    return np.asarray(records), np.asarray(returns)


def estimates(matrix, response):
    fitted = []
    regularizer = .03 * np.eye(matrix.shape[1])
    for fold in (0, 1):
        rows, values = matrix[fold:feedback.TRAIN:2], response[fold:feedback.TRAIN:2]
        fitted.append(np.linalg.solve(rows.T @ rows + regularizer, rows.T @ values))
    return np.asarray(fitted)


def choose(plan, targets, centers, metric, fitted):
    forecasts = fitted.reshape(2, len(plan.cues), len(centers)) @ credit_features(targets, centers, metric).T
    supported = np.min(forecasts, axis=0)
    return tuple((cue, int(np.argmax(values)) + 1 if values.max() > 0. else 0)
                 for cue, values in zip(plan.cues, supported, strict=True))


def fit(trials, reference, plan, count, parameters, seed):
    spatial = Reachability(parameters)
    bank = spatial.targets()
    if bank is None:
        return (), None
    targets, metric = bank
    encoded = tuple(map(tuple, targets.tolist()))
    actor = Controller(reference, plan, parameters, (), encoded, True, seed=f'{seed}:transient-capture')
    policy = discovery.base.DeadlineController(actor)
    data = collect(trials, plan, count, spatial, targets, metric, (policy,) * (feedback.TRAIN + feedback.CHECK))
    if data is None:
        return (), None
    matrix, response = data
    fitted = estimates(matrix, response)
    predicted = matrix[feedback.TRAIN:] @ fitted.mean(axis=0)
    error = float(np.square(predicted - response[feedback.TRAIN:]).mean())
    choices = choose(plan, targets, targets, metric, fitted)
    return (((TAG, 'cue', (astuple(plan), parameters, choices, encoded)), ()),), error


def portfolio(trials, reference, plan, count, parameters, seed):
    spatial = Reachability(parameters)
    bank = spatial.targets()
    if bank is None:
        return events.goals(trials, reference, plan, count, parameters, seed,
                            controller=geometry.Controller, tag=geometry.TAG)
    targets, metric = bank
    encoded = tuple(map(tuple, targets.tolist()))
    moving = Controller(reference, plan, parameters, (), encoded, True, seed=f'{seed}:transient-capture')
    stationary = geometry.Controller(reference, plan, parameters, (), True, seed=f'{seed}:event-goal')
    fixed = stationary.feedback.targets
    centers = np.concatenate((targets, fixed))
    policies = [discovery.base.DeadlineController(actor) for actor in (stationary, moving, moving, stationary)]
    data = collect(trials, plan, count, spatial, centers, metric, policies * (feedback.TRAIN // len(policies)))
    if data is None:
        return (), None
    fitted = estimates(*data)
    stationary_choices = tuple((cue, (0, goal) if goal else fragments.REFERENCE)
                               for cue, goal in choose(plan, fixed, centers, metric, fitted))
    transient_choices = choose(plan, targets, centers, metric, fitted)
    settled = (((geometry.TAG, 'cue', (astuple(plan), parameters, stationary_choices)), ()),)
    transient = (((TAG, 'cue', (astuple(plan), parameters, transient_choices, encoded)), ()),)
    candidates = [geometry.restore(reference, trials.span - 1, settled, evidence=True),
                  restore(reference, trials.span - 1, transient, evidence=True)]
    values = [[], []]
    for index in (0, 1, 1, 0) * (feedback.CHECK // 4):
        observation = trials.sample(candidates[index], 'reachable_candidate_screen')
        if observation is None:
            return (), None
        values[index].append(observation[1])
    difference = mean(values[1]) - mean(values[0])
    return (transient if difference > .05 * (1. - trials.floor) else settled), difference
