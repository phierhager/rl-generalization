"""Recover a public integer chart from matched protected command pulses."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import combinations, product
from math import gcd
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import additive_return_transition_development as model
from wide_transfer import command_readout_evidence_development as readouts
from wide_transfer import terminal_reward_direction_development as review
from wide_transfer.first_disagreement_comparison import protected


NAMESPACE = 'engineering-public-pulse-chart'
DRAWS = range(2308370, 2308378)
FIT, VALIDATE, ASSESS = 48, 16, 24
FIT_PULSES, CHECK_PULSES = 8, 4
MAX_DIVISOR = readouts.SEARCH_RESIDUE


def pulse_histories(panel, identity, seed, commands, fallback, lags):
    family, law, _ = identity
    random = Random(seed)
    replies, charge = [], 0
    for index in range(FIT_PULSES + CHECK_PULSES):
        prefix = tuple(random.choice(commands) for _ in range(random.randrange(4, 24)))
        suffix_random = Random(f'{seed}:suffix:{index}')
        suffix = tuple(suffix_random.choice(commands) for _ in range(lags - 1))
        group = []
        for command in commands:
            (history,), spent = review.probe(panel, family, law, f'{seed}:{index}',
                                             readouts.Prefix((*prefix, command, *suffix), fallback), 1)
            words, _, _ = history
            if len(words) < len(prefix) + lags + 1:
                return (), charge + spent
            group.append(tuple(readouts.unwrap(word) for word in words[:len(prefix) + lags + 1]))
            charge += spent
        if any(words[:-lags] != group[0][:-lags] for words in group[1:]):
            raise ValueError('a matched pulse must share the public prefix before the intervention')
        if any(type(word) is not int or word < 0 for words in group for word in words[-lags:]):
            return (), charge
        replies.append(tuple(words[-lags:] for words in group))
    return tuple(replies), charge


def lag_replies(histories, lag):
    return tuple(tuple(words[lag - 1] for words in group) for group in histories)


def pulse_groups(panel, identity, seed, commands, fallback):
    histories, charge = pulse_histories(panel, identity, seed, commands, fallback, 1)
    return lag_replies(histories, 1), charge


def circular_gaps(values, period):
    ordered = np.sort(values, axis=-1)
    gaps = np.diff(ordered, axis=-1, append=ordered[..., :1] + period)
    return ordered, gaps


def matching_effects(pulses, modulus):
    observations = np.asarray(pulses)
    effects = (observations[0] - observations[0, 0]) % modulus
    return effects if np.all((observations - observations[:, :1]) % modulus == effects) else None


def recovered_modulus(pulses, max_reading):
    fit = np.asarray(pulses[:FIT_PULSES])
    differences = [sorted(set(fit[:, right] - fit[:, left])) for left, right in combinations(range(fit.shape[1]), 2)]
    if max(map(len, differences)) != 2:
        return None
    wraps = [int(pair[1] - pair[0]) for pair in differences if len(pair) == 2]
    modulus = gcd(*wraps)
    if not max(max_reading, max(map(max, pulses))) < modulus <= np.iinfo(np.int32).max:
        return None
    return modulus if matching_effects(pulses, modulus) is not None else None


def echo_hypotheses(pulses, max_reading, modulus=None):
    modulus = recovered_modulus(pulses, max_reading) if modulus is None else modulus
    if modulus is None:
        return
    effects = matching_effects(pulses, modulus)
    if effects is None:
        return
    yield from ordered_effects(modulus, effects)


def ordered_effects(modulus, effects):
    for step in sorted({int((right - left) % modulus) for left, right in product(effects, repeat=2)}):
        if gcd(step, modulus) != 1:
            continue
        inverse = pow(step, -1, modulus)
        ordinal = effects * inverse % modulus
        ordered, gaps = circular_gaps(ordinal, modulus)
        labels = (ordinal - ordered[(gaps.argmax() + 1) % len(ordered)]) % modulus
        if len(set(labels)) == len(effects) and labels.max() <= len(effects) and labels[0] < labels[-1]:
            yield modulus, inverse, labels


def evidence(histories, commands):
    order = {command: index for index, command in enumerate(commands)}
    pairs = [(readouts.unwrap(word), order[command]) for words, actions, _ in histories
             for command, word in zip(actions, words[1:]) if command in order]
    if not pairs or any(type(word) is not int or word < 0 for word, _ in pairs):
        return None
    return np.asarray(sorted(set(pairs)), dtype=np.int64).T


@dataclass(frozen=True)
class Chart:
    modulus: int
    inverse: int
    origin: int
    lower: int
    divider: int
    width: int
    labels: tuple

    def decode(self, word):
        if type(word) is int and 0 <= word < self.modulus:
            return (word * self.inverse - self.origin) % self.modulus - self.lower
        return None

    def matches(self, measures):
        readings, assigned = measures
        if readings.max() >= self.modulus:
            return False
        decoded = (readings * self.inverse - self.origin) % self.modulus - self.lower
        return bool(np.all(decoded >= 0) and np.all(decoded // self.divider % self.width == np.asarray(self.labels)[assigned]))


def episode_chart(measures, modulus, inverse, labels, divider, width):
    readings, assigned = measures
    order, gaps = circular_gaps(readings * inverse % modulus, modulus)
    gap = gaps.argmax()
    if gaps[gap] <= modulus // 2:
        return None
    origin = int((order[gap] + gaps[gap] // 2) % modulus)
    decoded = (readings * inverse - origin) % modulus
    period = width * divider
    remainder, spaces = circular_gaps((decoded - labels[assigned] * divider) % period, period)
    gap = spaces.argmax()
    span = period - spaces[gap]
    if span >= divider:
        return None
    phase = remainder[(gap + 1) % len(remainder)] - (divider - 1 - span) // 2
    lower = int(phase + period * ((decoded.min() - phase) // period - 1))
    return int(np.ptp(decoded)), Chart(modulus, inverse, origin, lower, divider, width, tuple(map(int, labels)))


def proposed_charts(measures, hypotheses):
    readings, assigned = measures
    stride = max(1, len(readings) // 192)
    readings, assigned = readings[::stride], assigned[::stride]
    for modulus, inverse, labels in hypotheses:
        for start in range(1, min(MAX_DIVISOR + 1, modulus), 128):
            dividers = np.arange(start, min(start + 128, MAX_DIVISOR + 1, modulus))
            scales = (dividers * inverse) % modulus
            ordered, gaps = circular_gaps(scales[:, None] * readings % modulus, modulus)
            largest = gaps.argmax(axis=1)
            spaces = gaps[np.arange(len(dividers)), largest]
            clear = spaces > modulus // 2
            cut = (ordered[np.arange(len(dividers)), largest] + spaces // 2) % modulus
            unwrapped = (scales[:, None] * readings - cut[:, None]) % modulus
            remainder = unwrapped - dividers[:, None] * labels[assigned]
            for width in range(int(labels.max()) + 1, len(labels) + 2):
                if width < len(labels):
                    continue
                periods = width * dividers[:, None]
                _, gaps = circular_gaps(remainder % periods, periods)
                eligible = clear & ((periods[:, 0] - gaps.max(axis=1)) < dividers)
                for scale, divider in zip(scales[eligible], dividers[eligible], strict=True):
                    yield episode_chart(measures, modulus, int(scale), labels, int(divider), width)


class RecodedPolicy(model.previous.live.Policy):
    def __init__(self, chart, layout, weights, commands, fallback):
        super().__init__(layout, weights, commands, fallback)
        self.chart = chart

    def start(self, observation):
        return self.chart.decode(super().start(observation))


def fit_actor(chart, histories, commands, fallback, horizon):
    if chart is not None:
        histories = [(tuple(chart.decode(readouts.unwrap(word)) for word in words), actions, payout)
                     for words, actions, payout in histories]
    layout = model.previous.live.select_layout(histories, commands, fallback)
    if layout is None:
        return None
    weights, _ = model.CREDIT.ordinary.credit.fit_factored(histories, layout, None, commands, horizon)
    if chart is None:
        return model.previous.live.Policy(layout, weights, commands, fallback)
    return RecodedPolicy(chart, layout, weights, commands, fallback)


def choose_hypothesis(train, held, hypotheses):
    charts = sorted((result for result in proposed_charts(train, hypotheses) if result is not None),
                    key=lambda item: (item[0], item[1].divider, item[1].width, item[1].inverse))
    chart = charts[0][1] if charts else None
    verified = chart is not None and held is not None and chart.matches(held)
    return chart, verified, len(hypotheses), len(charts)


def choose_chart(train, pulses, held):
    hypotheses = tuple(echo_hypotheses(pulses, int(train[0].max()))) if pulses and train is not None else ()
    return choose_hypothesis(train, held, hypotheses) if hypotheses else (None, False, 0, 0)


def evaluate(identity):
    family, law, draw = identity
    panel, seed = readouts.FAMILIES[family], f'{NAMESPACE}:{family}:{law}:{draw}'
    scout = model.CREDIT.ordinary.credit.protected_scout
    (train, commands, fallback, horizon, _, charges), _ = scout(panel, identity, f'{seed}:fitting',
                                                               count=FIT, with_witness=False)
    (check, _, _, _, _, _), check_charge = scout(panel, identity, f'{seed}:verification',
                                                 count=VALIDATE, with_witness=False)
    pulses, pulse_charge = pulse_groups(panel, identity, f'{seed}:pulses', commands, fallback)
    floor, span = panel.FAMILIES[family].baseline, panel.ceiling(family, law) - panel.FAMILIES[family].baseline

    def result(actor):
        if actor is None:
            return None
        assessed, _ = review.probe(panel, family, law, f'{seed}:assessment', actor, ASSESS)
        return (mean(payout for _, _, payout in assessed) - floor) / span

    held = evidence(check, commands)
    rows = []
    for count in (FIT // 2, FIT):
        source = train[:count]
        chart, verified, hypotheses, charts = choose_chart(evidence(source, commands), pulses, held)
        raw = fit_actor(None, source, commands, fallback, horizon)
        decoded = fit_actor(chart, source, commands, fallback, horizon) if verified else None
        rows.append(dict(family=family, law=law, draw=draw, fit=count, fit_charge=sum(charges[:count]),
                         check_charge=check_charge, pulse_charge=pulse_charge,
                         hypotheses=hypotheses, fitting_charts=charts, verified=verified,
                         inferred_modulus=chart.modulus if chart else None, chart_divider=chart.divider if chart else None,
                         unaltered_gain=result(raw), decoded_gain=result(decoded)))
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=4)
    cli.add_argument('--smoke', action='store_true')
    args = cli.parse_args()
    roster = product(readouts.FAMILIES, ('dynamics', 'observation'), DRAWS[:1] if args.smoke else DRAWS)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for rows in pool.map(evaluate, roster) for row in rows])
