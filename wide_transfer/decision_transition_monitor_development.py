"""Compare readout and decision-direction forecasts on authenticated live traces."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import live_ordinary_readout_credit_development as learner
from wide_transfer import ordinal_gain_change_development as ordinal
from wide_transfer import protected_numeric_challenger_development as disclosed


NAMESPACE = 'engineering-decision-transition-monitor'
DRAWS = range(2306250, 2306266)
LAWS = 'stationary', 'dynamics', 'objective', 'observation', 'aliased', 'misdirected'
FAMILIES = disclosed.FROST, disclosed.DELTA
ARMS = 'paired_gain', 'public_transition', 'decision_transition'
PILOT, ALPHA, RIDGE = 8, .005, .05
live, spacing = learner.live, learner.live.boundary.spacing


class Forecast:
    """Fit a frozen one-step forecast and score its decision-relevant projection."""

    def __init__(self, actor):
        self.actor = actor
        self.commands = {command: index for index, command in enumerate(actor.commands)}
        self.indicator = np.eye(len(self.commands))
        self.features = {}
        self.calibration = []
        self.transition = None

    def public_features(self, word):
        if word not in self.features:
            self.features[word] = self.actor.geometry.features(word)
        return self.features[word]

    def episode(self, trial):
        words, actions = live.evidence.words_and_commands(trial, include_terminal=True)
        current, response = [], []
        for word, command, successor in zip(words[:-1], actions, words[1:], strict=True):
            if command not in self.commands:
                continue
            before, after = self.public_features(word), self.public_features(successor)
            if before is not None and after is not None:
                current.append(np.concatenate((before, self.indicator[self.commands[command]])))
                response.append(after)
        return (np.asarray(current), np.asarray(response)) if current else None

    def update(self, episode):
        if self.transition is None:
            self.calibration.append(episode)
            if len(self.calibration) == PILOT:
                inputs, outputs = (np.concatenate(part) for part in zip(*self.calibration, strict=True))
                self.mean = outputs.mean(axis=0)
                self.scale = np.maximum(outputs.std(axis=0), .05)
                self.transition = np.linalg.solve(inputs.T @ inputs + RIDGE * np.eye(inputs.shape[1]),
                                                  inputs.T @ (outputs - self.mean))
                logits = outputs @ self.actor.weights
                self.decision_scale = max(float(np.median(np.ptp(logits, axis=1))), 1e-4)
                self.calibration.clear()
            return None

        inputs, actual = episode
        predicted = self.mean + inputs @ self.transition
        errors = actual - predicted
        public_error = float(np.mean((errors / self.scale) ** 2))
        logits, innovation = predicted @ self.actor.weights, errors @ self.actor.weights
        top = np.argsort(-logits, axis=1, kind='stable')[:, :2]
        rows = np.arange(len(logits))
        best, alternative = top.T
        contrast_error = innovation[rows, best] - innovation[rows, alternative]
        margin = logits[rows, best] - logits[rows, alternative]
        decision_error = float(np.mean((contrast_error / (self.decision_scale + margin)) ** 2))
        return -public_error, -decision_error


def collect(identity):
    original = spacing.monitor
    selected, observations = [], []

    def capture(batch):
        prior = original(batch)

        def factory(frame, roles):
            class Renewal(prior(frame, roles)):
                def pair_wrapper(self, pair):
                    parent = super().pair_wrapper(pair)

                    def record(native, checked, reference, policy, mode, order, score, floor):
                        start = checked.spent
                        result = parent(native, checked, reference, policy, mode, order, score, floor)
                        trial, value, baseline, _, receipts = result
                        actor = getattr(policy, 'base', None)
                        if (not isinstance(actor, learner.Policy) or trial is None or baseline is None
                                or len(receipts) != 2 or not all(valid for _, valid in receipts)
                                or mode != self.capability.catalogue.ordinary or value < floor):
                            return result
                        if not selected:
                            selected.append((policy, Forecast(actor)))
                        original_policy, forecast = selected[0]
                        if policy is original_policy:
                            episode = forecast.episode(trial)
                            if episode is not None:
                                scores = forecast.update(episode)
                                observations.append((start, checked.spent, value - baseline, scores))
                        return result

                    return record

            return Renewal

        return factory

    with patch.object(spacing, 'monitor', capture):
        header, trace = learner.collect(disclosed.disclosed, identity, learner.FACTORED, NAMESPACE)
    return header, trace, observations


def evaluate(identity, *, verify=False):
    family, law, draw = identity
    header, trace, observations = collect(identity)
    if verify and (header, trace) != learner.collect(disclosed.disclosed, identity, learner.FACTORED, NAMESPACE):
        raise ValueError('passive forecasts must reproduce the untouched operating trace')
    switch, early = header['switch'], header['clocks']['early']
    if not observations:
        return [dict(family=family, law=law, draw=draw, arm=arm, observed=0, scored=0,
                     switch=switch, original_alarm=None, alarm=None, early=False) for arm in ARMS]
    initial = observations[0][0]
    original_alarm = min((time for time, _ in trace['alarms'] if time >= initial), default=None)
    process = [ordinal.OrdinalWatch(f'{NAMESPACE}:{family}:{draw}:rank', ALPHA) for _ in ARMS]
    alarms = [None] * len(ARMS)
    scored = [(start, finish, (gain, *scores)) for start, finish, gain, scores in observations if scores is not None
              and (original_alarm is None or finish < original_alarm)]
    for start, finish, values in scored:
        for i, value in enumerate(values):
            if alarms[i] is None and process[i].observe(value):
                alarms[i] = start, finish
    output = []
    for arm, item in zip(ARMS, alarms, strict=True):
        start, at = item if item is not None else (None, None)
        output.append(dict(family=family, law=law, draw=draw, arm=arm, observed=len(observations), scored=len(scored),
                           before_pairs=sum(finish <= switch for _, finish, _ in scored),
                           after_pairs=sum(start >= switch for start, _, _ in scored),
                           initial=initial, switch=switch, original_alarm=original_alarm, alarm_start=start, alarm=at,
                           early=at is not None and switch <= start <= at <= early,
                           pre_alarm=at is not None and at <= switch, trace_final=trace['scores']['final']['gain']))
    return output


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=4)
    cli.add_argument('--smoke', action='store_true')
    cli.add_argument('--verify', action='store_true')
    args = cli.parse_args()
    cases = product(FAMILIES, LAWS, DRAWS[:1] if args.smoke else DRAWS)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        measure = partial(evaluate, verify=args.verify)
        write_csv(args.output, [row for group in pool.map(measure, cases) for row in group])
