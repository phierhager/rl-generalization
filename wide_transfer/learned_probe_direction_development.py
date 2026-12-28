"""Estimate the sign of probe information from independent within-block comparisons."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

import numpy as np
from scipy.stats import fisher_exact

from confirmatory.study import write_csv
from wide_transfer import checked_serial_readout_development as serial
from wide_transfer import live_inventory_scope_transfer_external as disclosed
from wide_transfer.scope_monitor_tasks import KEEP


CORRELATION = disclosed.tasks.CORRELATION
CONDITIONS = 'symmetric', 'opposite_lag_directions', 'uninformative'
ARMS = 'fixed_odd', 'learned_gaps', 'checked_gaps'
GAPS = 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 4, 4, 4, 6, 6, 6
SIGN_MINIMUM, REQUIRED = .10, 8
FIT, ASSESS = 128, 32
RESERVED, DRAWS = 2324499, range(2324500, 2324512)


class UnequalReports(disclosed.tasks.CensoredCorrelation):
    """A disclosed stress test with separately controlled flip rates and censoring."""

    rates_by_mode = .20, .98

    def initialize(self):
        super().initialize()
        shocks = []
        for age, (flip, missing, grade) in enumerate(self.shocks):
            mode = self.modes[min(age // self.period, len(self.modes) - 1)]
            frequency = self.rates_by_mode[mode]
            # The inherited law includes a forced flip in the second mode.
            event = flip < (1. - frequency if mode else frequency)
            shocks.append((0. if event else 1., 0. if missing < .45 else 1., grade))
        self.shocks = shocks


class SymmetricReports(UnequalReports):
    rates_by_mode = .027, .973


class UninformativeReports(UnequalReports):
    rates_by_mode = .5, .5


TASKS = dict(zip(CONDITIONS, (SymmetricReports, UnequalReports, UninformativeReports), strict=True))


class Panel:
    ceiling = staticmethod(disclosed.ceiling)

    def __init__(self, condition):
        self.task = TASKS[condition]

    def Episodes(self, family, law, switch, seed):
        with patch.object(disclosed, 'TASKS', {family: self.task}):
            return disclosed.Episodes(family, law, switch, seed)


def pairs(words, readout):
    reports = []
    for time, word in enumerate(words):
        if word in readout.decisions:
            break
        if word in readout.signals:
            reports.append((time, word))
    return [(right_time - left_time, 1 if left == right else -1)
            for (left_time, left), (right_time, right) in zip(reports, reports[1:])]


def comparisons(episodes, readout):
    by_gap = defaultdict(list)
    for lots, _ in episodes:
        for words, _ in lots:
            transitions = pairs(words, readout)
            if len(transitions) >= 2 and transitions[0][0] == 1:
                (_, anchor), (gap, sign), *_ = transitions
                by_gap[gap].append((anchor, sign))
    return by_gap


def moments(evidence_by_gap):
    result = {}
    for gap, evidence in evidence_by_gap.items():
        if len(evidence) < REQUIRED:
            continue
        anchors, observed = zip(*evidence, strict=True)
        result[gap] = mean(left * right for left, right in evidence) - mean(anchors) * mean(observed)
    return result


def validated_directions(episodes, readout):
    split = len(episodes) // 2
    first = comparisons(episodes[:split], readout)
    second = comparisons(episodes[split:], readout)
    left, right = moments(first), moments(second)
    directions = {}
    for gap in sorted(set(left) & set(right)):
        if left[gap] * right[gap] > 0. and min(abs(left[gap]), abs(right[gap])) >= SIGN_MINIMUM:
            directions[gap] = mean((left[gap], right[gap]))
    checked = {}
    for gap in directions:
        table = np.zeros((2, 2), dtype=int)
        for anchor, observed in first[gap] + second[gap]:
            table[int(anchor > 0), int(observed > 0)] += 1
        if fisher_exact(table).pvalue <= .05 / len(set(GAPS)):
            checked[gap] = directions[gap]
    # The anchor needs a reproducible within-block association with its own direction.
    return (directions if directions.get(1, 0.) > 0. else {},
            checked if checked.get(1, 0.) > 0. else {})


class QueryPolicy:
    guards, table = {}, {}

    def __init__(self, readout, commands, fallback, seed, weights=None, labels=None):
        self.readout, self.commands, self.fallback = readout, commands, fallback
        self.random, self.weights, self.labels = Random(seed), weights, labels
        self.representation = self

    def start(self, observation):
        return self.advance((0, (), (), serial.unwrap(observation)), KEEP, observation)

    def advance(self, state, _command, observation):
        time, scheduled, reports, _ = state
        word = serial.unwrap(observation)
        if word == self.readout.reset:
            times = (0, 2, 4, 6, 8, 10) if self.labels is not None else (0, 1, 1 + self.random.choice(GAPS))
            return 0, times, (), word
        time += 1
        if word in self.readout.signals:
            reports = (*reports, (time, word))
        return time, scheduled, reports, word

    def action(self, state, _remaining, abort=False):
        time, scheduled, reports, word = state
        if abort:
            return self.fallback
        if word in self.readout.decisions:
            return (self.random.choice(self.commands) if self.labels is None
                    else self.labels[decision_class(reports, self.weights)])
        return self.readout.probe if time in scheduled and word not in self.readout.after else KEEP


def decision_class(reports, weights):
    value = sum(weights.get(right_time - left_time, 0.) * (1 if left == right else -1)
                for (left_time, left), (right_time, right) in zip(reports, reports[1:]))
    return 1 + int(value > 0.) - int(value < 0.)


def fit_actions(episodes, readout, commands, weights):
    features = np.zeros((len(episodes), 3, len(commands)))
    values = np.asarray([payout for _, payout in episodes])
    indices = {command: slot for slot, command in enumerate(commands)}
    for n, (lots, _) in enumerate(episodes):
        for words, actions in lots:
            reports = []
            for time, (word, command) in enumerate(zip(words, actions, strict=True)):
                if word in readout.decisions:
                    features[n, decision_class(reports, weights), indices[command]] += 1. / len(lots)
                    break
                if word in readout.signals:
                    reports.append((time, word))
    design = features.reshape(len(episodes), -1)
    design -= design.mean(axis=0)
    coefficients = np.linalg.solve(design.T @ design + .015 * np.eye(design.shape[1]),
                                   design.T @ (values - values.mean()))
    return tuple(commands[index] for index in coefficients.reshape(3, len(commands)).argmax(axis=1))


def collect(panel, seed, count, builder):
    rows, commands, cost, invalid = serial.evidence.gather(panel, CORRELATION, 'stationary', seed, count, builder)
    if invalid or len(rows) != count:
        raise ValueError('the directional comparisons require complete protected resets')
    return rows, commands, cost


def measure(identity):
    condition, draw = identity
    panel = Panel(condition)
    seed = f'disclosed-learned-lag-directions:{condition}:{draw}'
    scout, commands, cost = collect(panel, f'{seed}:scout', serial.DISCOVER + serial.CHECK,
        lambda actions, fallback: serial.evidence.Uniform(actions, fallback, f'{seed}:scout-actions'))
    readout = serial.infer(scout[:serial.DISCOVER], commands)
    base = dict(condition=condition, draw=draw, scout_charge=cost)
    if readout is None:
        return [dict(base, arm=arm, selected=False, gain=0.) for arm in ARMS]
    holdout = serial.batches(scout[serial.DISCOVER:], readout.reset)
    if serial.checked_layout(holdout, readout, commands) < serial.MIN_PROBE_ADVANTAGE:
        return [dict(base, arm=arm, selected=False, gain=0.) for arm in ARMS]
    training, _, fit_cost = collect(panel, f'{seed}:fit', FIT,
        lambda actions, fallback: QueryPolicy(readout, actions, fallback, f'{seed}:targeted-logger'))
    episodes = serial.batches(training, readout.reset)
    weights, adjusted = validated_directions(episodes, readout)
    models = {'fixed_odd': dict.fromkeys(range(1, readout.period, 2), 1.),
              'learned_gaps': weights, 'checked_gaps': adjusted}
    output = []
    for arm in ARMS:
        proposed = models[arm]
        labels = fit_actions(episodes, readout, commands, proposed)
        even_support = any(gap % 2 == 0 for gap in proposed)
        eligible = arm == 'fixed_odd' or even_support and labels[0] != labels[2]
        gain, charge = 0., 0
        if eligible:
            test, _, charge = collect(panel, f'{seed}:assessment', ASSESS,
                lambda actions, fallback: QueryPolicy(readout, actions, fallback, f'{seed}:evaluation', proposed, labels))
            gain = mean(row[-1] for row in test)
        output.append(dict(base, arm=arm, selected=eligible, gain=gain, fit_charge=fit_cost, assessment_charge=charge,
                           empirical_gaps=tuple(sorted(weights)), adjusted_gaps=tuple(sorted(adjusted)),
                           covariance_gap_1=weights.get(1), covariance_gap_2=weights.get(2), covariance_gap_4=weights.get(4),
                           label_low=labels[0], label_high=labels[2]))
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    draws = (RESERVED,) if args.smoke else DRAWS
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        write_csv(args.output, [row for rows in executor.map(measure, product(CONDITIONS, draws)) for row in rows])
