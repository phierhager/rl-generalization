"""Compute the attainable conditional safety power of a fixed audit checkpoint."""

import argparse
from math import ceil, log, log1p
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.stats import beta, binom

from confirmatory.study import write_json
from wide_transfer.study import ALPHA_HARM
from wide_transfer.triggered_audit_evaluation import DRAWS_PER_CELL
from wide_transfer.triggered_audit_transfer import ALPHA, ARMS, CLOCK, PHASES, RISK


CONDITIONS = 15
PLANNING_EXPOSURE = .90
PLANNING_POWER = .95


def zero_loss_requirement(tail, risk):
    """Minimum sample count with a one-sided exact zero-loss bound at most risk."""
    if not 0 < tail < 1 or not 0 < risk < 1:
        raise ValueError("tail and risk must be interior probabilities")
    return ceil(log(tail) / log1p(-risk))


def conditional_gate_power(samples, exposure, tail, risk):
    """Risk-only pass probability under zero true losses and fair randomized assignment."""
    if type(samples) is not int or samples < 1 or not 0 <= exposure <= 1 or not 0 < tail < 1 or not 0 < risk < 1:
        raise ValueError("provide a positive audit count and valid probabilities")
    counts = np.arange(1, samples + 1)
    lower = beta.ppf(tail, counts, samples - counts + 1)
    upper = np.ones(samples)
    upper[:-1] = beta.ppf(1 - tail, counts[:-1] + 1, samples - counts[:-1])
    required = np.ceil(log(tail) / np.log1p(-risk * lower / upper))
    return float(binom.pmf(counts, samples, exposure) @ binom.sf(required - 1, counts, .5))


def assessment_power(draws, exposures_needed, probability):
    return float(binom.sf(exposures_needed - 1, draws, probability))


def summarize():
    tail = ALPHA / (5 * len(ARMS) * len(PHASES))
    harm_tail = ALPHA_HARM / (3 * len(ARMS) * len(PHASES) * CONDITIONS)
    individual = zero_loss_requirement(tail, RISK)
    outer = zero_loss_requirement(harm_tail, RISK)
    window = list(range(*CLOCK))
    best_release = mean(float(binom.sf(individual - 1, n, .5)) for n in window)
    rates = {}
    for exposure in (1., .95, PLANNING_EXPOSURE, .8, .7):
        powers = {n: conditional_gate_power(n, exposure, tail, RISK) for n in window}
        inadequate = [n for n in window if assessment_power(DRAWS_PER_CELL, outer, exposure * powers[n]) < PLANNING_POWER]
        earliest = max(inadequate, default=window[0] - 1) + 1
        minimum = earliest if earliest <= window[-1] else None
        rates[str(exposure)] = dict(
            original_release_probability=mean(powers.values()),
            original_assessment_power=assessment_power(DRAWS_PER_CELL, outer, exposure * mean(powers.values())),
            earliest_count_for_planning_power=minimum,
            planned_assessment_power=assessment_power(DRAWS_PER_CELL, outer, exposure * mean(value for n, value in powers.items() if n >= minimum))
            if minimum is not None else None,
        )
    return dict(individual_tail=tail, individual_zero_loss_exposures=individual, outer_tail=harm_tail,
                outer_zero_loss_exposures=outer, nested_draws=DRAWS_PER_CELL, sampled_first=CLOCK[0], sampled_last=CLOCK[1] - 1,
                universal_release_probability_upper=best_release,
                universal_early_safety_power_upper=assessment_power(DRAWS_PER_CELL, outer, best_release),
                planning_exposure=PLANNING_EXPOSURE, planning_power=PLANNING_POWER, scenarios=rates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, summarize())
