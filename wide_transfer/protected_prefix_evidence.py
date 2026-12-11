"""Test gain and both harm probabilities on prefixes of a randomized audit."""

from dataclasses import dataclass
from math import log

import numpy as np
from scipy.special import logsumexp

from online_study.learning import BET_FRACTIONS
from wide_transfer.triggered_audit_transfer import MIN_GAIN, RISK


@dataclass(frozen=True)
class PrefixEvidence:
    gain: int | None
    harm: int | None
    exposed_harm: int | None
    joint: int | None


def mixture(increments):
    return logsumexp(np.cumsum(increments, axis=0), axis=1) - log(increments.shape[1])


def event_upper(events, episodes, alpha):
    """Invert the bounded betting test for an upper rate at an audit stopping time."""
    if not 0 <= events <= episodes or not 0 < alpha < 1:
        raise ValueError('provide coherent event counts and an error allowance')
    event_logs = events * np.log1p(-BET_FRACTIONS)
    lower, upper = 0., 1.
    for _ in range(24):
        rate = (lower + upper) / 2.
        totals = event_logs + (episodes - events) * np.log1p(BET_FRACTIONS * rate / (1. - rate))
        if logsumexp(totals) - log(len(BET_FRACTIONS)) >= -log(alpha):
            upper = rate
        else:
            lower = rate
    return upper


def audit_prefix(samples, floor, alpha, *, gain=MIN_GAIN, harm_limit=RISK):
    """Return first crossing times for bounded returns under a stable reset law.

    The two policies must remain fixed and have equal assignment probability.
    The assignment coin is independent of the first disagreement event. The
    raw outcome may fall below the paid protection floor. Any bounds used to
    calibrate a monitor from the stopped stream must also be time-uniform.
    """
    if not 0 <= floor <= 1 or not 0 < alpha < 1 or not 0 <= gain < 1 or not 0 < harm_limit < 1:
        raise ValueError('provide a valid floor, error allowance, gain target and harm limit')
    if not samples:
        return PrefixEvidence(None, None, None, None)
    clocks = np.asarray([sample.finished for sample in samples])
    values = np.asarray([sample.value for sample in samples])
    if np.any(np.diff(clocks) <= 0) or not np.all((0 <= values) & (values <= 1)):
        raise ValueError('audit episodes need bounded outcomes and strictly increasing charges')
    candidate = np.asarray([sample.candidate for sample in samples], dtype=bool)
    different = np.asarray([sample.disagreement for sample in samples], dtype=bool)
    contrast = 2. * different * np.where(candidate, values - floor, floor - values)
    lower = -2. * max(floor, 1. - floor)
    gain_logs = np.log1p((contrast[:, None] - gain) * BET_FRACTIONS / (gain - lower))
    risk_bets = np.append(BET_FRACTIONS, 1.)
    with np.errstate(divide='ignore'):
        harm_logs = np.log1p((harm_limit - (values < floor)[:, None]) * risk_bets / (1. - harm_limit))
    crossed = np.column_stack((mixture(gain_logs), mixture(np.where(candidate[:, None], harm_logs, 0.)),
                               mixture(np.where((candidate & different)[:, None], harm_logs, 0.)))) >= -log(alpha)
    times = []
    for qualifying in (*crossed.T, crossed.all(axis=1)):
        hits = np.flatnonzero(qualifying)
        times.append(int(clocks[hits[0]]) if hits.size else None)
    return PrefixEvidence(*times)
