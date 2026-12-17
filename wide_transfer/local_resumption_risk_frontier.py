"""Separate safe local resumption from resumption on an old public label."""

import argparse
from collections import defaultdict
from dataclasses import dataclass, replace
from fractions import Fraction
from math import comb
from pathlib import Path

from confirmatory.study import write_csv


RISK_LIMIT = Fraction(1, 20)
CLOCKS = 16, 32, 64
STOP, LOCAL, CHECKED, ORACLE = ARMS = 'retreat', 'resume_on_reading', 'checked_resumption', 'oracle_scope'
FIXTURES = {
    'clean_reentry': (Fraction(9, 10), Fraction(1, 2000), Fraction(0)),
    'masked_change': (Fraction(9, 10), Fraction(1, 2000), Fraction(1, 4)),
    'tight_risk_budget': (Fraction(9, 10), Fraction(3, 1000), Fraction(1, 4)),
}
HIDDEN_HARM = Fraction(1, 4)


@dataclass(frozen=True)
class State:
    used: int = 0
    clean: bool = True
    checked: bool = True
    retired: bool = False


def quota(hazard, horizon):
    return max(count for count in range(horizon+1) if 1-(1-hazard)**count <= RISK_LIMIT)


def available(state, policy):
    if state.retired:
        return 'reference'
    if policy == CHECKED:
        if not state.checked:
            return 'check'
        if not state.clean:
            return 'reference'
    if policy == ORACLE and not state.clean:
        return 'reference'
    return 'operate'


def propagate(known, hazard, hidden, horizon, policy):
    cap = quota(hazard, horizon)
    probability = {State(): Fraction(1)}
    loss, gain, probes = Fraction(0), Fraction(0), Fraction(0)
    for _ in range(horizon):
        following = defaultdict(Fraction)
        for state, mass in probability.items():
            lost_scope = replace(state, checked=False, retired=state.retired or policy == STOP)
            following[replace(lost_scope, clean=True)] += mass*(1-known)*(1-hidden)
            if hidden:
                following[replace(lost_scope, clean=False)] += mass*(1-known)*hidden

            present = mass*known
            step = available(state, policy) if state.used < cap else 'reference'
            if step == 'check':
                probes += present
                following[replace(state, checked=True)] += present
            elif step == 'operate':
                current_hazard = hazard if state.clean else HIDDEN_HARM
                loss += present*current_hazard
                survived = present*(1-current_hazard)
                gain += survived
                following[replace(state, used=state.used+1)] += survived
            else:
                following[state] += present
        probability = following
    if sum(probability.values()) + loss != 1:
        raise ValueError('the reentry dynamics must preserve the total episode probability')
    exposure = 1-sum(mass for state, mass in probability.items() if not state.used)
    return gain/horizon, loss, exposure, probes


def verify_clean(known, hazard, horizon, cap, policy):
    if policy == STOP:
        return (sum((known*(1-hazard))**i for i in range(1, cap+1))/horizon,
                hazard*sum(known**i*(1-hazard)**(i-1) for i in range(1, cap+1)))
    if policy in (LOCAL, ORACLE):
        outcomes = tuple(Fraction(comb(horizon, count))*known**count*(1-known)**(horizon-count)
                         for count in range(horizon+1))
        gain = sum(mass*sum((1-hazard)**i for i in range(1, min(count, cap)+1))
                   for count, mass in enumerate(outcomes))/horizon
        loss = sum(mass*(1-(1-hazard)**min(count, cap)) for count, mass in enumerate(outcomes))
        return gain, loss
    return None


def report():
    for fixture, (known, hazard, hidden) in FIXTURES.items():
        for horizon in CLOCKS:
            for policy in ARMS:
                gain, loss, exposure, probes = propagate(known, hazard, hidden, horizon, policy)
                conditional = loss/exposure if exposure else None
                if policy != LOCAL and conditional is not None and conditional > RISK_LIMIT:
                    raise ValueError('the conditional safety cap must hold for every authenticated policy')
                cap = quota(hazard, horizon)
                if not hidden:
                    independent = verify_clean(known, hazard, horizon, cap, policy)
                    if independent is not None and (gain, loss) != independent:
                        raise ValueError('the independent opportunity calculation differs from propagation')
                yield dict(fixture=fixture, horizon=horizon, policy=policy, maximum_scoped_steps=cap,
                           gain=float(gain), unconditional_harm=float(loss), exposure=float(exposure),
                           conditional_harm=None if conditional is None else float(conditional), checks=float(probes))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.output, list(report()))
