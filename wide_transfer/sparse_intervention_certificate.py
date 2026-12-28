"""Certify sparse policy departures from an independent logged trajectory sample."""

from dataclasses import dataclass
from itertools import combinations
from math import log, sqrt
from types import MappingProxyType
from typing import Mapping

import numpy as np

from wide_transfer.study import upper_binomial


@dataclass(frozen=True)
class MomentEvidence:
    horizon: int
    degree: int
    base_harm_upper: float
    gain_lower: Mapping
    harm_increment_upper: Mapping


def subsets(items, maximum):
    for order in range(1, maximum + 1):
        yield from combinations(items, order)


def estimate(samples, radius, tail):
    """Use an empirical Bernstein radius for one direction of an independent bounded mean."""
    count = samples.size
    width = 2. * radius
    logarithm = log(2. / tail)
    penalty = sqrt(2. * float(samples.var(ddof=1)) * logarithm / count)
    penalty += 7. * width * logarithm / (3. * (count - 1))
    return float(samples.mean()), penalty


def validate(payout, harm, logging_propensity, alternative_propensity, global_minimum, *, degree, alpha=.05):
    """Propensity bounds must cover relevant histories beyond those sampled."""
    payout, harm, logging, alternative, floor = (
        np.asarray(value) for value in (payout, harm, logging_propensity, alternative_propensity, global_minimum)
    )
    if (logging.ndim != 2 or alternative.shape != logging.shape or payout.shape != (logging.shape[0],)
            or harm.shape != payout.shape or floor.shape != (logging.shape[1],) or logging.shape[0] < 2):
        raise ValueError('provide matched logged trajectories with propensities at every decision')
    if (type(degree) is not int or not 1 <= degree <= logging.shape[1] or not 0 < alpha < 1.
            or not np.all((0. < floor) & (floor <= 1.)) or not np.all((floor <= logging) & (logging <= 1.))
            or not np.all((0. <= alternative) & (alternative <= 1.)) or not np.all((0. <= payout) & (payout <= 1.))
            or not np.all((harm == 0) | (harm == 1))):
        raise ValueError('validate bounded payouts, binary harms and positive logger support')

    horizon = logging.shape[1]
    moments = tuple(subsets(range(horizon), degree))
    budget = alpha / (2*len(moments) + 1)
    radius = np.maximum(1., 1./floor - 1.)
    base = upper_binomial(int(harm.sum()), len(harm), budget)
    gain_lower, harm_upper = {}, {}
    changes = alternative/logging - 1.
    for moment in moments:
        bound = float(radius[list(moment)].prod())
        if not np.isfinite(bound):
            raise ValueError('the declared propensity floor yields an unbounded moment range')
        weight = changes[:, moment].prod(axis=1)
        gain, spread = estimate(weight*payout, bound, budget)
        gain_lower[moment] = max(-bound, gain-spread)
        increase, spread = estimate(weight*harm, bound, budget)
        harm_upper[moment] = min(bound, increase+spread)
    return MomentEvidence(horizon, degree, base, MappingProxyType(gain_lower), MappingProxyType(harm_upper))


def certificate(evidence, schedule):
    selected = tuple(sorted(schedule))
    if (len(selected) > evidence.degree or len(set(selected)) != len(selected)
            or any(type(time) is not int or not 0 <= time < evidence.horizon for time in selected)):
        raise ValueError('every selected decision needs a prospectively validated moment')
    terms = tuple(subsets(selected, len(selected)))
    gain = max(-1., sum(evidence.gain_lower[term] for term in terms))
    harm = min(1., max(0., evidence.base_harm_upper + sum(evidence.harm_increment_upper[term] for term in terms)))
    return gain, harm


def choose(evidence, max_harm=.05):
    if not 0 <= max_harm <= 1:
        raise ValueError('provide a probability limit for harm')
    approved = []
    for schedule in subsets(range(evidence.horizon), evidence.degree):
        gain, harm = certificate(evidence, schedule)
        if gain > 0 and harm <= max_harm:
            approved.append((schedule, gain, harm))
    return max(approved, key=lambda item: item[1], default=None)
