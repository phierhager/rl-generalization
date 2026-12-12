"""Calculate the gain ceiling when the consequential action time is uncertain."""

from dataclasses import dataclass
from math import fsum, isclose

import numpy as np


@dataclass(frozen=True)
class OpportunityCoverage:
    scheduled: float
    observed: float


@dataclass(frozen=True)
class SafeOpportunity:
    success: float
    harm: float
    success_upper: float


def coverage(opportunity, interventions, sensitivity, false_positive):
    """Return the best chance of intervening at the single useful decision.

    One decision time is sampled from the supplied prior. A readout is
    independently positive with the sensitivity at that time and otherwise
    with the false-positive rate. Interventions supply no extra information
    before the horizon. At most the given number of commands may change.
    """
    weights = tuple(float(value) for value in opportunity)
    if (not weights or not all(0. <= value <= 1. for value in weights)
            or not isclose(fsum(weights), 1., abs_tol=1e-12, rel_tol=0.)
            or type(interventions) is not int or not 0 <= interventions <= len(weights)
            or not 0. <= sensitivity <= 1. or not 0. <= false_positive <= 1.):
        raise ValueError('provide a normalized opportunity law and valid signal and intervention limits')
    scheduled = fsum(sorted(weights, reverse=True)[:interventions])
    following = np.zeros(interventions + 1)
    for weight in reversed(weights):
        positive = np.maximum(false_positive * following[1:],
                              sensitivity * weight + false_positive * following[:-1])
        negative = np.maximum((1. - false_positive) * following[1:],
                              (1. - sensitivity) * weight + (1. - false_positive) * following[:-1])
        following[1:] = positive + negative
    return OpportunityCoverage(scheduled, min(1., float(following[-1])))


def _priced_stop(horizon, sensitivity, false_positive, price):
    """Optimize correct interventions minus a price on harm using prefix counts."""
    ratios = ((1. - sensitivity) / (1. - false_positive), sensitivity / false_positive)
    nominal = (1. - false_positive, false_positive)
    following = np.zeros((horizon + 1, 2))
    for time in range(horizon - 1, -1, -1):
        current = np.zeros((time + 1, 2))
        earlier_positives = np.arange(time + 1)
        for signal, probability in enumerate(nominal):
            positives = earlier_positives + signal
            earlier = positives * ratios[1] + (time + 1 - positives) * ratios[0] - ratios[signal]
            success = np.full(time + 1, ratios[signal] / horizon)
            harm = (earlier + horizon - time - 1) / horizon
            stop = np.column_stack((success, harm))
            wait = following[signal:signal + time + 1]
            preferred = stop[:, 0] - price * stop[:, 1] > wait[:, 0] - price * wait[:, 1]
            current += probability * np.where(preferred[:, None], stop, wait)
        following = current
    return following[0]


def safe_single_intervention(horizon, sensitivity, false_positive, harm_limit):
    """Bound optimal success with uniform timing and harm from any wrong intervention.

    The decision-maker may abstain or make one intervention. A mixture of two
    causal policies attains the reported success under the harm budget. The
    supporting objective with a nonnegative harm price gives a success ceiling.
    """
    if (type(horizon) is not int or horizon < 1 or not 0. < sensitivity < 1.
            or not 0. < false_positive < 1. or not 0. <= harm_limit <= 1.):
        raise ValueError('provide a positive horizon, interior signal rates, and a valid harm budget')
    more = _priced_stop(horizon, sensitivity, false_positive, 0.)
    if more[1] <= harm_limit:
        return SafeOpportunity(float(more[0]), float(more[1]), float(more[0]))
    ratios = ((1. - sensitivity) / (1. - false_positive), sensitivity / false_positive)
    lower, upper = 0., 1. + max(ratios) / ((horizon - 1) * min(ratios))
    less = np.zeros(2)
    ceiling = float(more[0])
    for _ in range(52):
        price = (lower + upper) / 2.
        result = _priced_stop(horizon, sensitivity, false_positive, price)
        ceiling = min(ceiling, float(result[0] + price * (harm_limit - result[1])))
        if result[1] <= harm_limit:
            upper, less = price, result
        else:
            lower, more = price, result
    weight = (harm_limit - less[1]) / (more[1] - less[1])
    success = float(less[0] + weight * (more[0] - less[0]))
    return SafeOpportunity(success, harm_limit, max(ceiling, success))
