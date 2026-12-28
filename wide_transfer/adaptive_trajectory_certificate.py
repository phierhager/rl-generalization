"""Test gain and raw harm on a log with predictable policy assignment weights."""

from dataclasses import dataclass
from math import log

import numpy as np

from online_study.learning import BET_FRACTIONS


@dataclass(frozen=True)
class Certificate:
    candidate: int
    first_release: int | None
    max_gain_log_e: float
    max_harm_log_e: float
    max_disagreement_harm_log_e: float


def certify(payouts, losses, compatible, mixtures, reference, *, minimum_gain=0., harm_limit=.05, alpha=.05, center=.5):
    """Find the first time each frozen candidate clears all three tests.

    Each row gives the policies that reproduce the complete recorded commands
    and the predictable, positive reset assignment weights for the same bank.
    The stable environment law is common to all labels that execute a path.
    Loss is a fixed Boolean event on the full raw outcome. The bank is fixed
    before logging. Each trial's weights are specified before its trajectory.
    """
    payouts, losses, compatible, mixtures = (np.asarray(value) for value in (payouts, losses, compatible, mixtures))
    if (compatible.ndim != 2 or not compatible.size or compatible.shape[1] < 2 or compatible.dtype.kind != 'b'
            or not np.all(compatible.any(axis=1)) or mixtures.shape != compatible.shape
            or not np.all(np.isfinite(mixtures) & (mixtures > 0.))
            or not np.allclose(mixtures.sum(axis=1), 1., rtol=0., atol=1e-12)):
        raise ValueError('provide complete compatibilities and positive normalized logger weights for a fixed bank')
    if (payouts.shape != (len(compatible),) or losses.shape != payouts.shape or losses.dtype.kind != 'b'
            or not np.all((0. <= payouts) & (payouts <= 1.))):
        raise ValueError('provide one bounded payout and one Boolean loss per trajectory')
    if (type(reference) is not int or not 0 <= reference < compatible.shape[1] or not 0. <= minimum_gain <= 1.
            or not 0. < harm_limit < 1. or not 0. < alpha < 1. or not 0. <= center <= 1.):
        raise ValueError('provide the reference, fixed gain and harm targets, testing error, and a common payout center')

    path_probability = np.sum(mixtures * compatible, axis=1)
    reference_matches = compatible[:, reference]
    candidates = [index for index in range(compatible.shape[1]) if index != reference]
    threshold = log(len(candidates) / alpha)
    results = []
    for candidate in candidates:
        candidate_matches = compatible[:, candidate]
        signed = candidate_matches.astype(float) - reference_matches
        # Each matched policy's assignment weight is a lower bound on the path propensity.
        common_floor = np.minimum(mixtures[:, candidate], mixtures[:, reference])
        difference = np.divide(common_floor * signed, path_probability) * (payouts - center)
        gain = (difference - common_floor * minimum_gain) / (max(center, 1. - center) + minimum_gain)
        risk = np.divide(mixtures[:, candidate] * candidate_matches, path_probability) * (harm_limit - losses)
        risk /= max(harm_limit, 1. - harm_limit)
        disagreement = risk * ~reference_matches
        scores = np.stack((gain, risk, disagreement), axis=1)
        log_wealth = np.cumsum(np.log1p(scores[:, :, None] * BET_FRACTIONS), axis=0)
        log_e = np.logaddexp.reduce(log_wealth, axis=2) - log(len(BET_FRACTIONS))
        maximum = np.maximum.accumulate(log_e, axis=0)
        crossing = np.flatnonzero((maximum >= threshold).all(axis=1))
        first = int(crossing[0]) + 1 if crossing.size else None
        results.append(Certificate(candidate, first, *map(float, maximum[-1])))
    return tuple(results)
