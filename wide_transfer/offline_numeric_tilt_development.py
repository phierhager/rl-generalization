"""Evaluate distribution-free directional gain on fresh offline protected logs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from importlib import import_module
from itertools import product
from math import exp, log, sqrt
from pathlib import Path
from random import Random
from statistics import mean, variance

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import live_ordinary_readout_credit_development as live
from wide_transfer import predictable_terminal_credit_development as credit
from wide_transfer.command_readout_evidence_development import CONVEYOR, FERMENTER, TRAP
from wide_transfer.live_recipe_excitation_external_tasks import BUOYANCY


DRAWS = range(2306100, 2306106)
NAMESPACE = 'engineering-offline-directional-readout'
SOURCES, VALIDATE, ASSESS = 48, 512, 96
ACTIVE = 8, 32
CASES = ((CONVEYOR, 'dynamics'), (TRAP, 'dynamics'), (FERMENTER, 'observation'), (BUOYANCY, 'objective'))


class Score:
    def __init__(self, policy, source):
        self.policy = policy
        self.geometry = policy.geometry
        self.words = lru_cache(maxsize=65_536)(self.features)
        seen = {word for words, actions, _ in source for word, action in zip(words[:len(actions)], actions, strict=True)
                if action in policy.commands}
        gaps = [np.ptp(raw) for word in sorted(seen) if (raw := self.words(word)) is not None]
        self.cutoff = float(np.median(gaps))

    def features(self, word):
        features = self.geometry.features(word)
        return features @ self.policy.weights if features is not None else None

    def get(self, word):
        raw = self.words(word)
        if raw is None:
            return None
        span = np.ptp(raw)
        return (raw - min(raw)) / span if span > 0. and span >= self.cutoff else None


class Tilt:
    guards, table = {}, {}

    def __init__(self, score, cap, step, seed):
        self.score, self.cap, self.step = score, cap, step
        self.random = Random(seed)
        self.commands, self.fallback = score.policy.commands, score.policy.fallback
        self.representation = self

    def start(self, observation):
        return credit.ordinary.credit.returns.unwrap(observation), 0

    def advance(self, context, previous, observation):
        word, used = context
        occurs = used < self.cap and self.score.get(word) is not None and previous in self.commands
        return credit.ordinary.credit.returns.unwrap(observation), used + occurs

    def action(self, context, _remaining, abort=False):
        if abort:
            return self.fallback
        word, used = context
        factors = self.score.get(word) if used < self.cap else None
        weights = None if factors is None or self.step == 0. else np.exp(self.step * factors)
        return self.random.choices(self.commands, weights=weights)[0]


def trajectory_direction(history, score, cap):
    words, actions, _ = history
    indices = {action: index for index, action in enumerate(score.policy.commands)}
    accepted = []
    for word, action in zip(words[:len(actions)], actions, strict=True):
        factors = score.get(word) if action in indices else None
        if factors is not None:
            accepted.append(factors[indices[action]] - np.mean(factors))
        if len(accepted) == cap:
            break
    return sum(accepted), len(accepted)


def lower_score(values, cap, origin, tail, *, trimmed):
    count = len(values)
    budget = log(2. / tail)
    scale = max(origin, 1. - origin)
    if trimmed:
        variance_proxy = scale**2 * cap / 4.

        def bias(radius):
            return 2. * variance_proxy * exp(-radius**2 / (2. * variance_proxy)) / radius

        radii = [factor * sqrt(variance_proxy) / 4 for factor in range(4, 21)]
        radius = min(radii, key=lambda value: bias(value) + 14. * value * budget / (3. * (count - 1)))
        bounded = np.clip(values, -radius, radius)
        correction = bias(radius)
    else:
        radius = cap * scale
        bounded, correction = values, 0.
    margin = sqrt(2. * variance(bounded) * budget / count) + 14. * radius * budget / (3. * (count - 1))
    estimate = mean(bounded) - margin - correction
    return estimate, radius, mean(values) - estimate


def evaluate(case, *, trimmed=False):
    module, family, law, draw = case
    panel = import_module(module)
    seed = f'{NAMESPACE}:{family}:{draw}'
    acquire = credit.ordinary.credit.protected_scout
    (source, commands, fallback, horizon, _, _), fit_charge = acquire(panel, (family, law, draw), f'{seed}:fit',
                                                                     count=SOURCES, with_witness=False)
    offers, dimensions = credit.policies(source, commands, horizon, fallback)
    if not dimensions:
        return []
    direction = Score(offers[1], source)
    budgets = (VALIDATE, 2048, 4096) if trimmed else (VALIDATE,)
    (held, _, _, _, _, lengths), _ = acquire(panel, (family, law, draw), f'{seed}:validation', count=max(budgets),
                                            with_witness=False)
    floor = panel.FAMILIES[family].baseline
    normalizer = 1. - floor
    origin = (mean(payoff for _, _, payoff in source) - floor) / normalizer
    baseline = Tilt(direction, 0, 0., f'{seed}:common-assessment')
    (reference,), _ = credit.ordinary.gather(panel, family, law, f'{seed}:assessment', (baseline,), ASSESS, 'tilt_reference')
    observations = {cap: tuple(trajectory_direction(trial, direction, cap) for trial in held) for cap in ACTIVE}
    cohort = []
    for cap, count in product(ACTIVE, budgets):
        observed = observations[cap][:count]
        outcomes = [(((row[2] - floor) / normalizer) - origin) * logged[0] for row, logged in zip(held[:count], observed, strict=True)]
        lower, radius, margin = lower_score(outcomes, cap, origin, .05 / (len(ACTIVE) * len(budgets)), trimmed=trimmed)
        step = max(0., lower) / (cap / 4.)
        certified = max(0., step * lower - cap * step**2 / 8.)
        candidate = Tilt(direction, cap, step, f'{seed}:common-assessment')
        (fresh,), assessed = credit.ordinary.gather(panel, family, law, f'{seed}:assessment', (candidate,), ASSESS, 'tilt_fresh_assessment')
        cohort.append(dict(family=family, law=law, draw=draw, decision_cap=cap, mean_affected=mean(row[1] for row in observed),
                           features=dimensions, offline_slope=mean(outcomes), slope_margin=margin, slope_lower=lower,
                           tilt_step=step, certified_gain=certified, protected_assessed_gain=(mean(fresh) - mean(reference)) / normalizer,
                           fit_charge=fit_charge, validation_resets=count, validation_charge=sum(lengths[:count]),
                           trimmed=trimmed, clipping_radius=radius, assessment_charge=assessed,
                           raw_loss=min(*reference, *fresh) < floor))
    return cohort


def cases(trimmed=False):
    from wide_transfer import live_recipe_excitation_external as panel

    draws = range(2306120, 2306123) if trimmed else DRAWS
    for (family, law), draw in product(CASES, draws):
        module = panel if family == BUOYANCY else live.readout.FAMILIES[family]
        yield module.__name__, family, law, draw


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=4)
    cli.add_argument('--trimmed', action='store_true')
    args = cli.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(partial(evaluate, trimmed=args.trimmed), cases(args.trimmed)) for row in group])
