"""Certificates for the information required by a constrained release decision."""

from dataclasses import dataclass
from math import log

import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp, rel_entr

from wide_transfer.decision_separation import probability_matrix


def information_lower(alternatives, target, risk, prior, marginal, multipliers):
    """Lower-bound the least possible release information for the given alternative worlds.

    Each world has nonnegative multipliers for gain, unconditional harm, and
    conditional harm. Setting the last column to zero uses only the first two
    constraints. The supplied marginal can be any policy distribution.
    """
    worlds, policies = alternatives.gain.shape
    prior, marginal, multipliers = (np.asarray(values, dtype=float) for values in (prior, marginal, multipliers))
    if (prior.shape != (worlds,) or marginal.shape != (policies,) or multipliers.shape != (worlds, 3)
            or any(np.any(column < 0) or not np.isfinite(column).all() for column in (prior, marginal, multipliers))
            or np.any(prior == 0) or not np.isclose(prior.sum(), 1.) or not np.isclose(marginal.sum(), 1.)
            or not 0 <= target <= 1 or not 0 <= risk <= 1):
        raise ValueError("provide normalized probabilities and one finite nonnegative multiplier triple per world")
    prior, marginal = prior / prior.sum(), marginal / marginal.sum()
    gain, harm, conditional = multipliers.T
    tilt = (gain[:, None] * alternatives.gain - harm[:, None] * alternatives.harm
            - conditional[:, None] * (alternatives.harm - risk * alternatives.exposure))
    if not np.isfinite(tilt).all():
        raise ValueError("the supplied multipliers produce unbounded scores")
    with np.errstate(divide="ignore"):
        normalizer = logsumexp(tilt + np.log(marginal), axis=1)
    max_slope = logsumexp(np.log(prior[:, None]) + tilt - normalizer[:, None], axis=0).max()
    with np.errstate(over="ignore"):
        tangent = 1 - np.exp(max_slope) - prior @ normalizer
    thresholds = prior @ (gain * target * alternatives.oracle_gain - harm * risk)
    return max(0., float(thresholds + tangent))


def release_information(prior, release):
    prior = np.asarray(prior, dtype=float)
    if (prior.ndim != 1 or not prior.size or not np.isfinite(prior).all()
            or np.any(prior <= 0) or not np.isclose(prior.sum(), 1.)):
        raise ValueError("provide a probability distribution with positive weight on every world")
    channel = probability_matrix(release, len(prior))
    prior = prior / prior.sum()
    return float(prior @ rel_entr(channel, prior @ channel).sum(axis=1))


@dataclass(frozen=True)
class SymmetricDecision:
    release_probability: float
    conditional_harm: float
    information: float


def symmetric_specialists(bad_fraction, wrong_loss, target, risk):
    """Solve the uniform symmetric case with one-unit gain or a fixed loss.

    Worlds are uniformly chosen equal-sized subsets of the bank. A subset
    marks the harmful specialists. Risk is capped both in total and upon
    nonretreat release. Wrong choices may also have zero gain.
    """
    if (not 0 < bad_fraction < 1 or not np.isfinite(wrong_loss) or wrong_loss < 0
            or not 0 <= target <= 1 or not 0 <= risk <= 1):
        raise ValueError("provide an interior bad fraction and valid loss, gain target and risk limit")
    if target == 0:
        return SymmetricDecision(0., 0., 0.)

    ceiling = min(bad_fraction, risk, (1 - target) / (1 + wrong_loss))

    def derivative(harm):
        return log(harm / bad_fraction) + wrong_loss * log((1 - harm) / (1 - bad_fraction))

    error = ceiling
    if error > 0 and derivative(error) > 1e-14:
        error = brentq(derivative, np.finfo(float).tiny, error)
    released = target / (1 - (1 + wrong_loss) * error)
    divergence = rel_entr(error, bad_fraction) + rel_entr(1 - error, 1 - bad_fraction)
    return SymmetricDecision(float(released), float(error), float(released * divergence))
