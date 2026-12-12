"""Test gain and both harm probabilities on prefixes of a randomized audit."""

from dataclasses import dataclass
from math import log

import numpy as np
from scipy.special import logsumexp

from online_study.learning import BET_FRACTIONS
from wide_transfer.triggered_audit_transfer import MIN_GAIN, RISK


HARM_FRACTIONS = np.append(BET_FRACTIONS, 1.)


@dataclass(frozen=True)
class PrefixEvidence:
    gain: int | None
    harm: int | None
    exposed_harm: int | None
    joint: int | None


def mixture(increments):
    return logsumexp(np.cumsum(increments, axis=0), axis=1) - log(increments.shape[1])


def log_factors(values, candidate, different, floor, gain, harm_limit):
    contrast = 2. * different * np.where(candidate, values - floor, floor - values)
    lower = -2. * max(floor, 1. - floor)
    gain_logs = np.log1p((contrast[:, None] - gain) * BET_FRACTIONS / (gain - lower))
    with np.errstate(divide='ignore'):
        harm_logs = np.log1p((harm_limit - (values < floor)[:, None]) * HARM_FRACTIONS / (1. - harm_limit))
    return gain_logs, np.where(candidate[:, None], harm_logs, 0.), np.where((candidate & different)[:, None], harm_logs, 0.)


def valid_audit(floor, alpha, gain, harm_limit):
    return 0 <= floor <= 1 and 0 < alpha < 1 and 0 <= gain < 1 and 0 < harm_limit < 1


def audit_arrays(samples):
    clocks = np.asarray([sample.finished for sample in samples])
    values = np.asarray([sample.value for sample in samples])
    if clocks[0] <= 0 or np.any(np.diff(clocks) <= 0) or not np.all((0 <= values) & (values <= 1)):
        raise ValueError('audit episodes need bounded outcomes and strictly increasing charges')
    candidate = np.asarray([sample.candidate for sample in samples], dtype=bool)
    different = np.asarray([sample.disagreement for sample in samples], dtype=bool)
    return clocks, values, candidate, different


class PrefixGate:
    """Update the same three betting mixtures as each complete episode arrives."""

    def __init__(self, floor, alpha, *, gain=MIN_GAIN, harm_limit=RISK):
        if not valid_audit(floor, alpha, gain, harm_limit):
            raise ValueError('provide a valid floor, error allowance, gain target and harm limit')
        self.floor, self.gain, self.harm_limit = floor, gain, harm_limit
        self.threshold = -log(alpha)
        self.last = 0
        self.wealth = (np.zeros(len(BET_FRACTIONS)), np.zeros(len(HARM_FRACTIONS)), np.zeros(len(HARM_FRACTIONS)))

    def add(self, sample):
        if not 0 <= sample.value <= 1 or sample.finished <= self.last:
            raise ValueError('audit episodes need bounded outcomes and strictly increasing charges')
        scores = log_factors(np.array([sample.value]), np.array([sample.candidate]), np.array([sample.disagreement]),
                             self.floor, self.gain, self.harm_limit)
        for wealth, increments in zip(self.wealth, scores, strict=True):
            wealth += increments[0]
        self.last = sample.finished
        return all(logsumexp(wealth) - log(len(wealth)) >= self.threshold for wealth in self.wealth)


def event_upper(events, episodes, alpha, fractions=BET_FRACTIONS):
    """Invert the bounded betting test for an upper rate at an audit stopping time."""
    if not 0 <= events <= episodes or not 0 < alpha < 1:
        raise ValueError('provide coherent event counts and an error allowance')
    with np.errstate(divide='ignore'):
        event_logs = events * np.log1p(-fractions) if events else np.zeros(len(fractions))
    threshold = -log(alpha)
    lower, upper = 0., 1.
    for _ in range(24):
        rate = (lower + upper) / 2.
        totals = event_logs + (episodes - events) * np.log1p(fractions * rate / (1. - rate))
        if logsumexp(totals) - log(len(fractions)) >= threshold:
            upper = rate
        else:
            lower = rate
    return upper


def certificate(samples, floor, alpha):
    """Invert the component tests at the actual release or audit stopping time."""
    if not samples or not valid_audit(floor, alpha, MIN_GAIN, RISK):
        raise ValueError('a policy certificate needs complete protected episodes and a valid error allowance')
    _, values, candidate, different = audit_arrays(samples)
    exposed = candidate & different
    harm = values < floor
    threshold = -log(alpha)
    factors = log_factors(values, candidate, different, floor, MIN_GAIN, RISK)
    approved = all(mixture(factor)[-1] >= threshold for factor in factors)
    contrast = 2. * different * np.where(candidate, values - floor, floor - values)
    support_lower = -2. * max(floor, 1. - floor)
    lower, upper = 0., 1.
    for _ in range(24):
        midpoint = (lower + upper) / 2.
        logs = np.log1p((contrast[:, None] - midpoint) * BET_FRACTIONS / (midpoint - support_lower)).sum(axis=0)
        if logsumexp(logs) - log(len(BET_FRACTIONS)) >= threshold:
            lower = midpoint
        else:
            upper = midpoint
    return dict(approved=approved, lower_gain=lower,
                harm_upper=event_upper(int((candidate & harm).sum()), int(candidate.sum()), alpha, HARM_FRACTIONS),
                conditional_harm_upper=event_upper(int((exposed & harm).sum()), int(exposed.sum()), alpha, HARM_FRACTIONS),
                displacement_lower=1. - event_upper(int((~different).sum()), len(samples), alpha))


def audit_prefix(samples, floor, alpha, *, gain=MIN_GAIN, harm_limit=RISK):
    """Return first crossing times for bounded returns under a stable reset law.

    The two policies must remain fixed and have equal assignment probability.
    The assignment coin is independent of the first disagreement event. The
    raw outcome may fall below the paid protection floor. Any bounds used to
    calibrate a monitor from the stopped stream must also be time-uniform.
    """
    if not valid_audit(floor, alpha, gain, harm_limit):
        raise ValueError('provide a valid floor, error allowance, gain target and harm limit')
    if not samples:
        return PrefixEvidence(None, None, None, None)
    clocks, values, candidate, different = audit_arrays(samples)
    factors = log_factors(values, candidate, different, floor, gain, harm_limit)
    crossed = np.column_stack(tuple(mixture(increments) for increments in factors)) >= -log(alpha)
    times = []
    for qualifying in (*crossed.T, crossed.all(axis=1)):
        hits = np.flatnonzero(qualifying)
        times.append(int(clocks[hits[0]]) if hits.size else None)
    return PrefixEvidence(*times)
