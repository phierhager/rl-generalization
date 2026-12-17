"""Calculate the cost and risk of revalidating scope with imperfect checks."""

import argparse
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from math import isclose, log, log1p
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer import local_resumption_risk_frontier as prior


RETREAT, READING, FIXED, SEQUENTIAL, REFERENCE_CHECK, ORACLE = ARMS = (
    'permanent_retreat', 'resume_on_reading', 'fixed_four_checks', 'sequential_check',
    'check_on_reference_then_sequential', 'scope_oracle',
)
FAMILIAR = .90
MASKED_CHANGE = .25
CLEAN_HAZARD, DIRTY_HAZARD = .0003, .25
RISK_LIMIT, CLEAN_ALLOWANCE = .05, .025
FALSE_SCOPE_BUDGET = (RISK_LIMIT - CLEAN_ALLOWANCE) * FAMILIAR
CLOCKS = 16, 32, 64
FIXED_LENGTH = 4
ANALYTIC_CONTROLS = {RETREAT: prior.STOP, READING: prior.LOCAL, ORACLE: prior.ORACLE}


@dataclass(frozen=True)
class CheckLaw:
    clean: float
    promised_dirty: float
    actual_dirty: float


SETTINGS = {
    'separated_checks': CheckLaw(.95, .10, .10),
    'weak_checks': CheckLaw(.70, .45, .45),
    'aliased_checks': CheckLaw(.70, .70, .70),
    'shifted_bad_response': CheckLaw(.95, .10, .76),
}


def visit_allowance(visit):
    return FALSE_SCOPE_BUDGET / (visit * (visit + 1))


def crossing_distribution(maximum, visit, clean, law, arm):
    """Probability of the first approval at each possible number of checks."""
    threshold = -log(visit_allowance(visit))
    positive = log(law.clean / law.promised_dirty)
    negative = log((1. - law.clean) / (1. - law.promised_dirty))
    probability = law.clean if clean else law.actual_dirty
    waiting = [1.]
    approvals = [0.] * (maximum + 1)
    limit = min(maximum, FIXED_LENGTH) if arm == FIXED else maximum
    for count in range(1, limit + 1):
        following = [0.] * (count + 1)
        for successes, mass in enumerate(waiting):
            following[successes] += mass * (1. - probability)
            following[successes + 1] += mass * probability
        if arm != FIXED or count == FIXED_LENGTH:
            for successes, mass in enumerate(following):
                if successes * positive + (count - successes) * negative >= threshold:
                    approvals[count] += mass
                    following[successes] = 0.
        waiting = following
    return tuple(approvals)


def clock_value(law, horizon, arm):
    risk_quota = min(horizon, int(log1p(-CLEAN_ALLOWANCE) / log1p(-CLEAN_HAZARD)))

    @cache
    def waits(visit, clean):
        if visit == 0 or arm == READING or (arm == ORACLE and clean):
            return ((0, 1.),), 0
        if arm in (RETREAT, ORACLE) or law.clean == law.promised_dirty:
            return (), 0
        initial_checks = int(arm == REFERENCE_CHECK)
        distribution = crossing_distribution(horizon + initial_checks, visit, clean, law, arm)
        if not clean and law.actual_dirty <= law.promised_dirty and sum(distribution) > visit_allowance(visit) + 1.e-12:
            raise ValueError('the protected null must satisfy its allocated false reentry bound')
        return (tuple((count - initial_checks, mass) for count, mass in enumerate(distribution) if mass),
                FIXED_LENGTH if arm == FIXED else horizon)

    @cache
    def continuation(steps, quota, visit):
        if not steps or not quota:
            return 0., 0., 1., 0.
        gain = harm = no_exposure = checked = 0.
        for length in range(steps + 1):
            after = max(0, steps - length - 1)
            length_mass = FAMILIAR ** length
            if length < steps:
                length_mass *= 1. - FAMILIAR
            modes = ((True, 1. - MASKED_CHANGE), (False, MASKED_CHANGE)) if visit else ((True, 1.),)
            for clean, mode_mass in modes:
                approvals, limit = waits(visit, clean)
                known_approval = 0.
                probability = length_mass * mode_mass
                hazard = CLEAN_HAZARD if clean else DIRTY_HAZARD
                for delay, mass in approvals:
                    if delay > length:
                        break
                    known_approval += mass
                    actions = min(quota, length - delay)
                    survive = (1. - hazard) ** actions
                    active_gain = (1. - hazard) * (1. - survive) / hazard
                    then_gain, then_harm, then_unexposed, then_checks = continuation(
                        after, min(quota - actions, after), visit + 1)
                    gain += probability * mass * (active_gain + survive * then_gain)
                    harm += probability * mass * (1. - survive + survive * then_harm)
                    if not actions:
                        no_exposure += probability * mass * then_unexposed
                    checked += probability * mass * (delay + survive * then_checks)
                remaining = max(0., 1. - known_approval)
                if remaining:
                    then_gain, then_harm, then_unexposed, then_checks = continuation(after, min(quota, after), visit + 1)
                    gain += probability * remaining * then_gain
                    harm += probability * remaining * then_harm
                    no_exposure += probability * remaining * then_unexposed
                    checked += probability * remaining * (min(length, limit) + then_checks)
        return gain, harm, no_exposure, checked

    total, harm, no_exposure, checks = continuation(horizon, risk_quota, 0)
    exposure = 1. - no_exposure
    return total / horizon, harm, exposure, checks, risk_quota


def report():
    for name, law in SETTINGS.items():
        for horizon in CLOCKS:
            oracle = clock_value(law, horizon, ORACLE)[0]
            for arm in ARMS:
                gain, harm, exposure, checks, quota = clock_value(law, horizon, arm)
                conditional = harm / exposure
                if arm in (SEQUENTIAL, REFERENCE_CHECK, FIXED) and law.actual_dirty <= law.promised_dirty:
                    if conditional > RISK_LIMIT or exposure < FAMILIAR - 1.e-12:
                        raise ValueError('the episode must preserve its exposure-conditional risk limit')
                if arm in ANALYTIC_CONTROLS:
                    expected, loss, exposed, _ = prior.propagate(Fraction('0.9'), Fraction('0.0003'),
                                                                  Fraction('0.25'), horizon, ANALYTIC_CONTROLS[arm])
                    if not all(isclose(x, float(y), rel_tol=0., abs_tol=1.e-11)
                               for x, y in zip((gain, harm, exposure), (expected, loss, exposed), strict=True)):
                        raise ValueError('the renewal calculation differs from the exact control propagation')
                yield dict(setting=name, horizon=horizon, arm=arm, gain=gain, oracle_fraction=gain / oracle,
                           unconditional_harm=harm, conditional_harm=conditional, exposure=exposure,
                           checks=checks, maximum_exposures=quota)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.output, list(report()))
