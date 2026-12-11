"""Calculate the gain ceiling when the consequential action time is uncertain."""

from dataclasses import dataclass
from math import fsum, isclose

import numpy as np


@dataclass(frozen=True)
class OpportunityCoverage:
    scheduled: float
    observed: float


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
