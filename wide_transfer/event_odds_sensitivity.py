"""Certify a single history-triggered substitution under a declared hidden-odds bound."""

from dataclasses import dataclass
from math import isfinite

import numpy as np

from wide_transfer.sparse_intervention_certificate import estimate
from wide_transfer.study import upper_binomial


@dataclass(frozen=True)
class Certificate:
    groups: tuple
    gain_lower: float
    harm_upper: float
    exposure_lower: float
    conditional_harm_upper: float | None


def transported_lower(observed, gamma):
    return max(observed / gamma, 1. - gamma * (1. - observed))


def transported_upper(observed, gamma):
    return min(gamma * observed, 1. - (1. - observed) / gamma)


def binary_upper(event, tail):
    return upper_binomial(int(event.sum()), len(event), tail) if len(event) else 1.


def binary_lower(event, tail):
    return 1. - binary_upper(~event, tail)


def payout_bound(payout, tail, *, lower):
    if len(payout) < 2:
        return 0. if lower else 1.
    point, margin = estimate(payout, .5, tail)
    return max(0., point-margin) if lower else min(1., point+margin)


def validate(groups, action, payout, harm, bank, *, gamma, alpha=.05):
    """Bound a finite bank of trigger groups using independent complete trajectories.

    Each group is fixed before the logged action. The action indicator names the
    substitution; the recorded continuation after that action belongs to the same
    reference process. The sensitivity bound is supplied independently of the log.
    """
    groups, action, payout, harm = map(np.asarray, (groups, action, payout, harm))
    bank = tuple(tuple(sorted(scope)) for scope in bank)
    if (groups.ndim != 1 or len(groups) < 2 or groups.dtype.kind not in 'iu'
            or any(sample.shape != groups.shape for sample in (action, payout, harm))
            or not np.isin(action, (0, 1)).all() or not np.isin(harm, (0, 1)).all()
            or not ((0. <= payout) & (payout <= 1.)).all()):
        raise ValueError('supply valid pre-action groups and bounded outcomes for complete trajectories')
    if not (isfinite(gamma) and gamma >= 1. and 0. < alpha < 1.
            and bank and len(set(bank)) == len(bank) and all(scope and len(set(scope)) == len(scope) for scope in bank)
            and all(isinstance(group, (int, np.integer)) for scope in bank for group in scope)):
        raise ValueError('supply a finite sensitivity bound and distinct nonempty candidate scopes')
    actions, harms = action.astype(bool), harm.astype(bool)
    supported = sorted(set().union(*bank))
    tail = alpha / (5 * len(supported) + 3 * len(bank))
    strata = {}
    for group in supported:
        in_group = groups == group
        reference, alternative = in_group & ~actions, in_group & actions
        mass_lower, mass_upper = binary_lower(reference, tail), binary_upper(reference, tail)
        return_lower = transported_lower(payout_bound(payout[alternative], tail, lower=True), gamma)
        replaced_upper = payout_bound(payout[reference], tail, lower=False)
        difference = return_lower - replaced_upper
        harm_upper = transported_upper(binary_upper(harms[alternative], tail), gamma)
        strata[group] = (min(mass_lower * difference, mass_upper * difference), mass_upper * harm_upper)

    certificates = []
    for scope in bank:
        selected = np.isin(groups, scope)
        retained = (~selected | actions) & harms
        gain_lower = sum(strata[group][0] for group in scope)
        transported_harm = sum(strata[group][1] for group in scope)
        overall_harm = min(1., binary_upper(retained, tail) + transported_harm)
        trigger_harm = binary_upper(selected & actions & harms, tail) + transported_harm
        exposure_lower = binary_lower(selected, tail)
        conditional = min(1., trigger_harm / exposure_lower) if exposure_lower else None
        certificates.append(Certificate(scope, max(-1., gain_lower), overall_harm, exposure_lower, conditional))
    return certificates


def choose(certificates, max_harm=.05):
    if not 0. <= max_harm <= 1.:
        raise ValueError('supply a probability limit for harm')
    return max((case for case in certificates if case.gain_lower > 0.
                and case.conditional_harm_upper is not None
                and max(case.harm_upper, case.conditional_harm_upper) <= max_harm),
               key=lambda case: case.gain_lower, default=None)
