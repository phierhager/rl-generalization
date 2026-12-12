"""Exact offline audit power when marginal action support hides a missing continuation."""

import argparse
from itertools import product
from math import ceil, log
from pathlib import Path

import numpy as np
from scipy.stats import binom

from confirmatory.study import write_csv


BASELINE, DELAYED_LOSS, MINIMUM_GAIN = .50, .35, .005
RISK, ALPHA = .05, .05
TARGET_AUDIT_POWER = .90


def nominal_return(actions):
    return .20 + .60 * sum(actions) / len(actions)


def shifted_return(actions, failure):
    repeated = any(first == second == 1 for first, second in zip(actions, actions[1:]))
    penalty = DELAYED_LOSS if failure and repeated else 0.
    return max(.20, nominal_return(actions) - penalty)


def passing_counts(exposures):
    """Largest loss count meeting the exact risk and bounded-mean gain audits."""
    tail = ALPHA / 2.
    maximum = binom.ppf(tail, exposures, RISK).astype(int)
    harm = maximum - (binom.cdf(maximum, exposures, RISK) > tail)
    sample_count = np.maximum(1, exposures)
    width = np.sqrt(log(1. / tail) / (2. * sample_count))
    gain = np.floor(exposures * (.80 - BASELINE - MINIMUM_GAIN - width) / DELAYED_LOSS).astype(int)
    return np.minimum(harm, gain)


def audit_probability(logged, relevant_probe_rate, failure_probability):
    exposures = np.arange(logged + 1)
    counts = passing_counts(exposures)
    passing = binom.cdf(counts, exposures, failure_probability)
    return float(binom.pmf(exposures, logged, relevant_probe_rate) @ passing)


def required_logs(rate):
    if rate == 0.:
        return None
    minimum = ceil(log(ALPHA / 2.) / log(1. - RISK))
    lower, upper = 0, minimum
    while binom.sf(minimum - 1, upper, rate) < TARGET_AUDIT_POWER:
        lower, upper = upper, upper * 2
    while upper - lower > 1:
        middle = (lower + upper) // 2
        if binom.sf(minimum - 1, middle, rate) >= TARGET_AUDIT_POWER:
            upper = middle
        else:
            lower = middle
    return upper


def conditions(horizon, probe_rate):
    logging_paths = [tuple((start + t) % 2 for t in range(horizon)) for start in (0, 1)]
    irrelevant, candidate = (0,) * horizon, (1,) * horizon
    if (any(shifted_return(path, True) != nominal_return(path) for path in (*logging_paths, irrelevant))
            or shifted_return(candidate, True) >= BASELINE):
        raise ValueError('the controlled laws did not establish the intended decision ambiguity')
    before_probe = .5 * (1. - 2. * probe_rate)
    with_probe = probe_rate + .5 * (1. - 4. * probe_rate)
    if abs(before_probe - with_probe) > 1.e-12:
        raise ValueError('the two loggers must have the same observed action marginals')
    return dict(horizon=horizon, action_one_marginal=before_probe,
                unsupported_history_action_mass_without_probe=(horizon - 1) / horizon,
                invariant_gain=round(nominal_return(candidate) - BASELINE, 12),
                damaging_world_gain=round(shifted_return(candidate, True) - BASELINE, 12))


def report(output):
    rows = []
    for horizon, probe_rate in product((4, 8, 16, 32), (0., .01, .05, .10, .25)):
        minimum = required_logs(probe_rate)
        for logged in sorted({1024, 4096, *(() if minimum is None else (minimum,))}):
            rows.append(dict(**conditions(horizon, probe_rate), relevant_probe_rate=probe_rate, logged_episodes=logged,
                             charged_interactions=logged * horizon, minimum_logs_for_90_percent_power=minimum,
                             power_if_invariant=audit_probability(logged, probe_rate, 0.),
                             unsafe_pass_with_positive_mean=audit_probability(logged, probe_rate, .12),
                             unsafe_pass_with_negative_mean=audit_probability(logged, probe_rate, 1.)))
    write_csv(output, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report(args.output)
