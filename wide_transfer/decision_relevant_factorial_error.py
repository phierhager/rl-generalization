"""Compute the cost of checking an additive projection in a particular decision direction."""

import argparse
from math import ceil, log
from pathlib import Path

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.deadline_identification_frontier import binary_kl


ALPHA, ERROR = .025, .05


def interaction(matrix):
    return matrix - matrix.mean(axis=0) - matrix.mean(axis=1)[:, None] + matrix.mean()


def direction(shape, candidate, reference):
    rows, cols = np.indices(shape)
    scores = np.zeros(shape)
    scores[candidate], scores[reference] = 1., -1.
    row_weights = ((rows == candidate[0]).astype(float) - (rows == reference[0])) / shape[1]
    column_weights = ((cols == candidate[1]).astype(float) - (cols == reference[1])) / shape[0]
    return scores - row_weights - column_weights


def example():
    base = np.full((4, 4), .5)
    base[:, 1] += .06
    candidate, reference = (0, 1), (0, 0)
    rectangle = np.array([[.06, -.06], [-.06, .06]])
    for kind, location in (('irrelevant', 2), ('reverses_gain', 0)):
        table = base.copy()
        table[location:location+2, location:location+2] += rectangle
        residual = interaction(table)
        apparent = (table-residual)[candidate] - (table-residual)[reference]
        effect = table[candidate] - table[reference]
        check = float(np.sum(direction(table.shape, candidate, reference) * table))
        if not np.isclose(effect-apparent, check, atol=1e-12):
            raise ValueError('the fixed contrast must recover the actual projection error')
        yield dict(record='example', comparison=kind, actions_per_event=4, true_lift=effect, additive_lift=apparent,
                   interaction_norm=float(np.linalg.norm(residual)), projected_error=check)


def budgets():
    required = log(2. / ALPHA) / (2. * ERROR**2)
    for width in (4, 8, 16):
        shape = width, width
        rows, cols = np.indices(shape)
        cost = 120 + 3 * rows + 5 * cols
        for kind, candidate in (('same_first_command', (0, 1)), ('both_commands_change', (1, 1))):
            weights = direction(shape, candidate, (0, 0))
            support = weights != 0.
            uniform = ceil(required * np.sum(weights**2))
            scale = np.sum(np.abs(weights) * np.sqrt(cost))
            allocated = np.ceil(required * scale * np.abs(weights) / np.sqrt(cost))
            radius = np.sqrt(log(2. / ALPHA) / 2. * np.sum(weights[support]**2 / allocated[support]))
            if radius > ERROR + 1e-12 or np.any(allocated[~support]):
                raise ValueError('the rounded allocation must satisfy the original accuracy and scope requirement')
            yield dict(record='budget', comparison=kind, actions_per_event=width, wanted_cells=int(support.sum()),
                       full_table_charge=int(uniform * cost.sum()),
                       uniform_support_charge=int(uniform * cost[support].sum()),
                       directional_charge=int(np.sum(allocated * cost)),
                       directional_resets=int(allocated.sum()), radius=float(radius))


def variance_upper(pilot, pairs, error):
    left, right = pilot.copy(), np.ones_like(pilot)
    threshold = log(len(pilot) / error) / pairs
    for _ in range(40):
        middle = (left + right) / 2.
        allowed = binary_kl(pilot, middle) <= threshold
        left = np.where(allowed, middle, left)
        right = np.where(allowed, right, middle)
    return np.minimum(.25, right / 2.)


def bernstein_budget(weights, variance, cost, error):
    confidence = log(2. / error)
    factor = np.abs(weights) * np.sqrt(variance / cost)
    precision = weights ** 2 * variance
    cheapest = None
    for fraction in (.25, .4, .55, .7, .8, .9):
        target = (fraction * ERROR) ** 2 / (2. * confidence)
        floor = np.maximum(1., np.ceil(2. * confidence * np.abs(weights) / (3. * (1. - fraction) * ERROR)))
        left, right = 0., float(factor @ cost) / target
        for _ in range(30):
            middle = (left + right) / 2.
            if np.sum(precision / np.maximum(floor, middle * factor)) <= target:
                right = middle
            else:
                left = middle
        allocated = np.ceil(np.maximum(floor, right * factor))
        radius = np.sqrt(2. * confidence * np.sum(precision / allocated))
        radius += 2. * confidence / 3. * np.max(np.abs(weights) / allocated)
        if radius > ERROR + 1e-12:
            raise ValueError('the variance-sensitive allocation exceeds the fixed directional radius')
        charged = int(allocated @ cost)
        cheapest = charged if cheapest is None else min(cheapest, charged)
    return cheapest


def calibration():
    rng = np.random.default_rng(947512)
    repeats = 128
    width = 8
    weights = direction((width, width), (1, 1), (0, 0))
    scope = weights != 0.
    row, col = np.indices(weights.shape)
    cost = (120 + 3*row + 5*col)[scope]
    weights = weights[scope]
    fixed = log(2. / ALPHA) / (2. * ERROR**2) * (np.abs(weights) @ np.sqrt(cost))
    hoeffding = int(np.ceil(fixed * np.abs(weights) / np.sqrt(cost)) @ cost)
    for case in ('low_noise', 'mixed_noise'):
        amplitude = np.full(len(cost), .035)
        if case == 'mixed_noise':
            amplitude[::3] = .22
        for pairs in (4, 16, 64, 256):
            observed = rng.binomial(pairs, .5, size=(repeats, len(cost))) * (4. * amplitude**2) / pairs
            charges, misses = [], 0
            pilot_charge = int(2 * pairs * cost.sum())
            for outcome in observed:
                bounds = variance_upper(outcome, pairs, ALPHA / 2.)
                misses += np.any(bounds < amplitude**2)
                charges.append(pilot_charge + bernstein_budget(weights, bounds, cost, ALPHA / 2.))
            yield dict(case=case, pilot_pairs_per_cell=pairs, calibration_repeats=repeats, hoeffding_charge=hoeffding,
                       pilot_charge=pilot_charge, median_total_charge=float(np.median(charges)),
                       tail_total_charge=float(np.quantile(charges, .95)), envelope_misses=int(misses))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--calibration-output', type=Path)
    args = cli.parse_args()
    write_csv(args.output, [*example(), *budgets()])
    if args.calibration_output:
        write_csv(args.calibration_output, list(calibration()))
