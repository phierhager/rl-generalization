"""Check gain estimates that reuse early reports affected by the compared policy."""

import argparse
from dataclasses import dataclass
from itertools import product
from math import log
from pathlib import Path

import numpy as np

from confirmatory.study import write_csv


TAIL = .05
FULL_CHARGE = 304
PREFIX_CHARGES = 24, 76, 152
BUDGETS = 128, 512, 2048, 8192
REPEATS = 4096
PILOT_FULL, PILOT_PREFIX = 16, 32
ALLOCATION = .33, .5, .67, .8
DIRECT, RESIDUAL, BLIND, CHECKED = ARMS = (
    'complete_returns', 'subtract_report_without_correction', 'corrected_unchecked_prefix', 'corrected_checked_prefix',
)


@dataclass(frozen=True)
class Scenario:
    name: str
    reference_report: float
    candidate_report: float
    candidate_offset: float
    report_effect: float
    surrogate: float
    noise: float
    invalid_prefix: bool = False

    def contrast(self):
        report_shift = 2. * (self.candidate_report-self.reference_report)
        return (self.candidate_offset + self.report_effect * report_shift, self.surrogate * report_shift,
                (-1. if self.invalid_prefix else 1.) * self.surrogate * report_shift)


SCENARIOS = (
    Scenario('stable_report', .5, .5, .05, .24, .22, .045),
    Scenario('report_changes_under_candidate', .60, .45, .125, .24, .22, .045),
    Scenario('negative_gain_hidden_by_centering', .60, .40, .06, .24, .22, .045),
    Scenario('stale_surrogate', .5, .5, .05, .24, -.22, .045),
    Scenario('weak_prognostic_signal', .5, .5, .05, .065, .22, .125),
    Scenario('short_prefix_changes_report_orientation', .60, .40, .06, .24, .22, .045, True),
)


class PairDistribution:
    def __init__(self, case, truncated=False):
        vectors = np.asarray(tuple(product((-1., 1.), repeat=4)))
        ref_signal, cand_signal, ref_noise, cand_noise = vectors.T
        p, q = case.reference_report, case.candidate_report
        if truncated and case.invalid_prefix:
            p, q = q, p
        self.probability = .25 * np.where(ref_signal > 0, p, 1.-p) * np.where(cand_signal > 0, q, 1.-q)
        contrast = cand_signal - ref_signal
        self.surrogate = case.surrogate * contrast
        self.complete = case.candidate_offset + case.report_effect * contrast + case.noise * (cand_noise-ref_noise)
        self.residual = self.complete - self.surrogate

    def sample(self, count, values, seed):
        frequency = np.random.default_rng(seed).multinomial(count, self.probability)
        mean = np.sum(frequency * values, axis=-1) / count
        second = np.sum(frequency * values**2, axis=-1) / count
        variance = np.maximum(0., second - mean**2) * count / (count-1)
        return mean, variance


def radius(variance, count, width, tail):
    confidence = log(2. / tail)
    return np.sqrt(2. * variance * confidence / count) + 7. * width * confidence / (3. * (count-1))


def plan(full, prefix, budget, prefix_charge, magnitude, seed):
    draws = np.full(REPEATS, PILOT_FULL)
    short = np.full(REPEATS, PILOT_PREFIX)
    _, var_y = full.sample(draws, full.complete, seed)
    _, var_r = full.sample(draws, full.residual, seed)
    _, var_m = prefix.sample(short, prefix.surrogate, seed+1)
    available = budget - PILOT_FULL * FULL_CHARGE - PILOT_PREFIX * prefix_charge
    baseline = available // FULL_CHARGE
    best = radius(var_y, baseline, 2., TAIL)
    complete = np.full(REPEATS, baseline)
    auxiliary = np.zeros(REPEATS, dtype=int)
    for fraction in ALLOCATION:
        reviews = int(fraction * available) // FULL_CHARGE
        reports = (available - reviews*FULL_CHARGE) // prefix_charge
        bound = (radius(var_r, reviews, 2.+4.*magnitude, TAIL/2.)
                 + radius(var_m, reports, 4.*magnitude, TAIL/2.))
        improve = bound < best
        complete[improve], auxiliary[improve], best[improve] = reviews, reports, bound[improve]
    return complete, auxiliary


def evaluate(case, prefix_charge, full_budget, seed):
    full, prefix = PairDistribution(case), PairDistribution(case, truncated=True)
    truth, nuisance, prefix_bias = case.contrast()
    if not np.isclose(full.probability @ full.complete, truth) or not np.isclose(
            prefix.probability @ prefix.surrogate, prefix_bias):
        raise ValueError('the simulated contrasts must match the exact population calculation')
    budget = FULL_CHARGE * full_budget
    magnitude = abs(case.surrogate)
    full_count = np.full(REPEATS, full_budget)
    zero = np.zeros(REPEATS, dtype=int)
    estimate, variance = full.sample(full_count, full.complete, seed+2)
    direct = estimate, estimate-radius(variance, full_count, 2., TAIL), full_count, zero, 0
    estimate, variance = full.sample(full_count, full.residual, seed+2)
    residual = estimate, estimate-radius(variance, full_count, 2.+4.*magnitude, TAIL), full_count, zero, 0

    selected, reports = plan(full, prefix, budget, prefix_charge, magnitude, seed)
    corrected = reports > 0
    estimate, variance = full.sample(selected, full.complete, seed+2)
    lower = estimate-radius(variance, selected, 2., TAIL)
    if corrected.any():
        chosen = selected[corrected]
        auxiliary = reports[corrected]
        residual_mean, residual_variance = full.sample(chosen, full.residual, seed+3)
        short_mean, short_variance = prefix.sample(auxiliary, prefix.surrogate, seed+4)
        mean = residual_mean + short_mean
        estimate[corrected] = mean
        lower[corrected] = (mean - radius(residual_variance, chosen, 2.+4.*magnitude, TAIL/2.)
                           - radius(short_variance, auxiliary, 4.*magnitude, TAIL/2.))
    pilot = PILOT_FULL * FULL_CHARGE + PILOT_PREFIX * prefix_charge
    adjusted = estimate, lower, selected, reports, pilot

    for arm, values in zip(ARMS, (direct, residual, adjusted, direct if case.invalid_prefix else adjusted), strict=True):
        estimate, lower, complete, auxiliary, pilot_charge = values
        spent = complete*FULL_CHARGE + auxiliary*prefix_charge + pilot_charge
        if any(spent > budget):
            raise ValueError('each strategy must stay inside the requested interaction budget')
        yield dict(scenario=case.name, arm=arm, prefix_charge=prefix_charge, full_budget=full_budget,
                   budget=budget, replications=REPEATS, true_gain=truth, actual_report_contrast=nuisance,
                   measured_prefix_contrast=prefix_bias, verified_prefix=not case.invalid_prefix,
                   mean_estimate=float(np.mean(estimate)), rmse=float(np.sqrt(np.mean((estimate-truth)**2))),
                   mean_lower=float(np.mean(lower)), coverage=float(np.mean(lower <= truth+1e-12)),
                   positive_certificate=float(np.mean(lower > 0.)), adjusted_share=float(np.mean(auxiliary > 0)),
                   mean_full_pairs=float(np.mean(complete)), mean_prefix_pairs=float(np.mean(auxiliary)),
                   mean_charge=float(np.mean(spent)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cells = product(SCENARIOS, PREFIX_CHARGES, BUDGETS)
    write_csv(args.output, [row for i, cell in enumerate(cells)
                            for row in evaluate(*cell, seed=721684+67*i)])
