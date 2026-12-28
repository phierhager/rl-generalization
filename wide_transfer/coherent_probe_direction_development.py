"""Test decision directions by comparing their complete protected policies."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import numpy as np
from scipy.stats import binomtest

from confirmatory.study import write_csv
from wide_transfer import learned_probe_direction_development as base


SCOUT, LOGGED, SCREEN, CHECK = 32, 32, 8, 16
MIN_RETURN_LIFT, TAIL = .08, .025
RESERVED, DRAWS = 2324599, range(2324600, 2324624)
CONSTANTS = 'first_constant', 'second_constant'


def productive_options(episodes, readout, commands):
    design, rewards = base.serial.design(episodes, readout, commands, 'constant')
    frequencies = design[:, 1]
    frequencies -= frequencies.mean(axis=0)
    modeled = np.linalg.solve(frequencies.T @ frequencies + .015 * np.eye(len(commands)),
                             frequencies.T @ (rewards - rewards.mean()))
    order = sorted(range(len(commands)), key=lambda index: (-modeled[index], index))
    return tuple(commands[index] for index in order[:2])


def bank(labels):
    first, second = labels
    offers = {name: ({}, (button,) * 3) for name, button in zip(CONSTANTS, labels, strict=True)}
    for feature, direction in (('gap_two', {2: 1.}), ('all_even', dict.fromkeys(range(2, 11, 2), 1.))):
        offers[feature + '_forward'] = direction, (first, first, second)
        offers[feature + '_reverse'] = direction, (second, first, first)
    return offers


def returns(panel, seed, attempts, readout, weights, labels):
    rows, _, cost = base.collect(panel, seed, attempts,
        lambda actions, fallback: base.QueryPolicy(readout, actions, fallback, seed, weights, labels))
    return [row[-1] for row in rows], cost


def comparison(values, comparator):
    difference = [right - left for right, left in zip(values, comparator, strict=True)]
    positive = sum(lift > 1.e-12 for lift in difference)
    negative = sum(lift < -1.e-12 for lift in difference)
    sign_tail = binomtest(positive, positive + negative, p=.5, alternative='greater').pvalue if positive + negative else 1.
    return mean(difference), sign_tail


def measure(identity):
    condition, draw = identity
    panel = base.Panel(condition)
    seed = f'disclosed-learned-lag-directions:{condition}:{draw}'

    def uniform(actions, fallback):
        return base.serial.evidence.Uniform(actions, fallback, f'{seed}:scout-actions')

    logs, commands, scout_cost = base.collect(panel, f'{seed}:scout', SCOUT, uniform)
    layout = base.serial.infer(logs[:SCOUT // 2], commands)
    output = dict(condition=condition, draw=draw, scout_charge=scout_cost, available=False, selected=False, gain=0.)
    if layout is None:
        return output
    check = base.serial.batches(logs[SCOUT // 2:], layout.reset)
    if base.serial.checked_layout(check, layout, commands) < base.serial.MIN_PROBE_ADVANTAGE:
        return output
    training, _, fit_cost = base.collect(panel, f'{seed}:fit', LOGGED,
        lambda actions, fallback: base.QueryPolicy(layout, actions, fallback, f'{seed}:targeted-logger'))
    credit = base.serial.batches(training, layout.reset)
    choices = productive_options(credit, layout, commands)
    offers = bank(choices)
    screened = {name: returns(panel, f'{seed}:screen', SCREEN, layout, weight, labels)
                for name, (weight, labels) in offers.items()}
    eligible = [name for name in offers if name not in CONSTANTS]
    chosen = max(eligible, key=lambda name: mean(screened[name][0]))
    measurements = {name: returns(panel, f'{seed}:check', CHECK, layout, *offers[name]) for name in (*CONSTANTS, chosen)}
    observed = [comparison(measurements[chosen][0], measurements[control][0]) for control in CONSTANTS]
    accepted = all(lift >= MIN_RETURN_LIFT and tail <= TAIL for lift, tail in observed)
    validation_cost = sum(cost for _, cost in (*screened.values(), *measurements.values()))
    gain, assessment = 0., 0
    if accepted:
        scored, assessment = returns(panel, f'{seed}:assessment', base.ASSESS, layout, *offers[chosen])
        gain = mean(scored)
    output.update(available=True, selected=accepted, gain=gain, candidate=chosen, fit_charge=fit_cost,
                  validation_charge=validation_cost, assessment_charge=assessment, first_action=choices[0],
                  second_action=choices[1], minimum_lift=min(lift for lift, _ in observed),
                  largest_tail=max(tail for _, tail in observed))
    return output


def matched(identity):
    with patch.object(base, 'ARMS', ('checked_gaps',)):
        reference, = base.measure(identity)
    coherent = measure(identity)
    if coherent['scout_charge'] != reference['scout_charge']:
        raise ValueError('the two approaches must share the initial protected readout evidence')
    if coherent['available'] and coherent['fit_charge'] + coherent['validation_charge'] != reference['fit_charge']:
        raise ValueError('the matched approaches must incur the same complete evidence charge')
    return (dict(reference, method='conditional_association'), dict(coherent, method='coherent_policy_returns'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=5)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    draws = (RESERVED,) if args.smoke else DRAWS
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        rows = [item for pair in executor.map(matched, product(base.CONDITIONS, draws)) for item in pair]
    write_csv(args.output, rows)
