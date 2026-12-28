"""Use one gain test for complete and early-report outcomes from independent protected resets."""

import argparse
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import prefix_prognostic_gain_development as earlier


BETS = np.r_[np.geomspace(.006, .29, 14), np.linspace(.31, .99, 18)]
SHORT_PAIRS = 0, 1, 3, 7, 15
REPEATS = earlier.REPEATS
POSITIVE_TARGET = .025
PILOT_FULL, PILOT_PREFIX = 16, 32
DIRECT, BLIND, CHECKED = ARMS = 'complete_return_bets', 'packet_bets_unchecked_prefix', 'packet_bets_checked_prefix'
NEAR = (
    replace(earlier.SCENARIOS[0], name='small_gain_stable_report', candidate_offset=.025),
    replace(earlier.SCENARIOS[1], name='small_gain_report_changes', candidate_offset=.097),
)
BOUNDARY = (
    replace(earlier.SCENARIOS[0], name='zero_gain_stable_report', candidate_offset=0.),
    replace(earlier.SCENARIOS[2], name='zero_gain_report_changes', candidate_offset=.096),
)
SCENARIOS = (*earlier.SCENARIOS, *NEAR, *BOUNDARY)


def packet(full, prefix, repeats, prediction_bound):
    if repeats == 0:
        return full.complete, full.probability, 1.
    short_values, membership = np.unique(prefix.surrogate, return_inverse=True)
    short_probs = np.bincount(membership, weights=prefix.probability)
    if len(short_values) != 3 or not np.allclose(np.diff(short_values), 2. * prediction_bound):
        raise ValueError('the development fixture requires the expected three early-score contrasts')
    weights = np.ones(1)
    for _ in range(repeats):
        weights = np.convolve(weights, short_probs)
    short_means = 2. * prediction_bound * np.arange(-repeats, repeats+1) / repeats
    outcomes = np.ravel(full.residual[:, None] + short_means)
    probability = np.ravel(full.probability[:, None] * weights)
    return outcomes, probability, 1. + 4. * prediction_bound


def choose(full, prefix, budget, prefix_charge, bound, seed):
    full_count, reports = np.full(REPEATS, PILOT_FULL), np.full(REPEATS, PILOT_PREFIX)
    _, var_y = full.sample(full_count, full.complete, seed)
    _, var_r = full.sample(full_count, full.residual, seed)
    _, var_z = prefix.sample(reports, prefix.surrogate, seed+1)
    chosen = np.zeros(REPEATS, dtype=int)
    best = np.full(REPEATS, -np.inf)
    for prefix_pairs in SHORT_PAIRS:
        variance = var_r + var_z / prefix_pairs if prefix_pairs else var_y
        span = 1. + 4. * bound if prefix_pairs else 1.
        num_packets = budget // (earlier.FULL_CHARGE + prefix_charge * prefix_pairs)
        normalized_target = POSITIVE_TARGET / span
        normalized_second = (variance + POSITIVE_TARGET**2) / span**2
        projected_log = BETS * normalized_target - .5 * normalized_second[:, None] * BETS**2
        forecast = projected_log.max(axis=1) * num_packets
        better = forecast > best
        chosen[better], best[better] = prefix_pairs, forecast[better]
    return chosen


def compare(draws, values, probabilities, limit, seed, replications=REPEATS):
    if (draws < 1 or np.max(np.abs(values)) > limit + 1e-12
            or not np.isclose(probabilities.sum(), 1.)):
        raise ValueError('each bounded packet needs a valid sampling law and nonempty budget')
    count = np.random.default_rng(seed).multinomial(draws, probabilities, size=replications)
    log_factors = np.log1p(values[:, None] * BETS / limit)
    logs = count @ log_factors
    peak = logs.max(axis=1)
    wealth = peak + np.log(np.exp(logs-peak[:, None]).mean(axis=1))
    return (count @ values) / draws, wealth >= -np.log(earlier.TAIL)


def evaluate(case, prefix_charge, full_budget, seed):
    full = earlier.PairDistribution(case)
    prefix = earlier.PairDistribution(case, truncated=True)
    truth, report_difference, prefix_difference = case.contrast()
    cost = earlier.FULL_CHARGE * full_budget
    pilot = PILOT_FULL*earlier.FULL_CHARGE + PILOT_PREFIX*prefix_charge
    direct, direct_certificate = compare(full_budget, full.complete, full.probability, 1., seed+2)
    direct_counts = np.full(REPEATS, full_budget, dtype=int)
    direct_value = direct, direct_certificate, np.zeros(REPEATS, dtype=int), direct_counts, 0
    bound = abs(case.surrogate)
    allocation = choose(full, prefix, cost - pilot, prefix_charge, bound, seed)
    estimate, certificate, counts = np.empty(REPEATS), np.empty(REPEATS, dtype=bool), np.empty(REPEATS, dtype=int)
    for repeats in SHORT_PAIRS:
        chosen = allocation == repeats
        cohort = int(chosen.sum())
        if not cohort:
            continue
        count = (cost-pilot) // (earlier.FULL_CHARGE + repeats*prefix_charge)
        values, probabilities, limit = packet(full, prefix, repeats, bound)
        expected = truth + (prefix_difference-report_difference if repeats else 0.)
        if not np.isclose(values @ probabilities, expected):
            raise ValueError('packet expectation must equal the direct contrast under the matched prefix laws')
        estimate[chosen], certificate[chosen] = compare(count, values, probabilities, limit, seed+30+repeats, cohort)
        counts[chosen] = count
    adjusted = estimate, certificate, allocation, counts, pilot
    for arm, result in zip(ARMS, (direct_value, adjusted, direct_value if case.invalid_prefix else adjusted), strict=True):
        gain, passed, repeats, full_count, pilot_charge = result
        spent = full_count*(earlier.FULL_CHARGE + repeats*prefix_charge) + pilot_charge
        if np.any(spent > cost):
            raise ValueError('every complete and prefix reset must fit the comparison budget')
        yield dict(scenario=case.name, arm=arm, budget=cost, full_budget=full_budget, prefix_charge=prefix_charge,
                   replications=REPEATS, true_gain=truth, true_report_difference=report_difference,
                   short_report_difference=prefix_difference, prefix_verified=not case.invalid_prefix,
                   positive_certificate=float(np.mean(passed)), adjusted_share=float(np.mean(repeats > 0)),
                   mean_report_pairs=float(np.mean(repeats*full_count)), mean_full_pairs=float(np.mean(full_count)),
                   mean_estimate=float(np.mean(gain)), rmse=float(np.sqrt(np.mean((gain-truth)**2))),
                   mean_charge=float(np.mean(spent)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    roster = product(SCENARIOS, earlier.PREFIX_CHARGES, (128, 256, 512, 2048))
    write_csv(args.output, [row for index, contents in enumerate(roster)
                            for row in evaluate(*contents, seed=584731+101*index)])
