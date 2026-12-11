"""Bound the challenge effect carried from protected assays into candidate contexts."""

from dataclasses import dataclass
from fractions import Fraction
from math import inf, nextafter

import numpy as np
from scipy.optimize import linprog


@dataclass(frozen=True)
class ChallengeEffect:
    lower: float
    limiting_effects: tuple[float, ...]
    assay_multipliers: tuple[float, ...]


def lower_effect(target_weights, assay_weights, assay_lowers, conditional_limits=None):
    """Minimize candidate-weighted effects consistent with the matched assay evidence.

    Each row of assay_weights standardizes both modes of an assay to the
    same context weights. Its lower bound must use the same conditional
    effect in each context as the candidate comparison. The caller supplies
    simultaneous lower bounds and any independently justified local limits.
    """
    target, weights, lowers = (np.asarray(x, dtype=float) for x in (target_weights, assay_weights, assay_lowers))
    if (target.ndim != 1 or not target.size or weights.ndim != 2 or weights.shape[1] != len(target)
            or not len(weights) or lowers.shape != (len(weights),)
            or not np.all((target >= 0.) & (target <= 1.)) or not np.all((weights >= 0.) & (weights <= 1.))
            or not np.isclose(target.sum(), 1., rtol=0., atol=1e-12)
            or not np.allclose(weights.sum(axis=1), 1., rtol=0., atol=1e-12)
            or not np.all((-1. <= lowers) & (lowers <= 1.))):
        raise ValueError('provide matched context weights and simultaneous bounds on probability differences')
    limits = np.tile((-1., 1.), (len(target), 1)) if conditional_limits is None else np.asarray(conditional_limits, dtype=float)
    if (limits.shape != (len(target), 2) or not np.all((-1. <= limits) & (limits <= 1.))
            or not np.all(limits[:, 0] <= limits[:, 1])):
        raise ValueError('each conditional effect requires an ordered feasible interval')
    fit = linprog(target, A_ub=-weights, b_ub=-lowers, bounds=limits, method='highs')
    if fit.status == 2:
        raise ValueError('the observed bounds contradict the shared conditional challenge effects')
    if not fit.success:
        raise ValueError(f'the challenge effect comparison could not be solved: {fit.message}')
    multipliers = tuple(np.maximum(-fit.ineqlin.marginals, 0.).tolist())
    multipliers_exact = tuple(map(Fraction, multipliers))
    # Evaluate a feasible dual exactly for the given numerical inputs.
    exact = sum(weight * Fraction(lower) for weight, lower in zip(multipliers_exact, lowers, strict=True))
    for amount, assay_column, (low, high) in zip(target, weights.T, limits, strict=True):
        coefficient = Fraction(amount) - sum(weight * Fraction(share)
                                             for weight, share in zip(multipliers_exact, assay_column, strict=True))
        exact += min(coefficient * Fraction(low), coefficient * Fraction(high))
    lower = float(exact)
    if Fraction(lower) > exact:
        lower = nextafter(lower, -inf)
    return ChallengeEffect(lower, tuple(fit.x.tolist()), multipliers)
