"""Design logging mixtures for signed policy-contrast evidence."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


@dataclass(frozen=True)
class ContrastDesign:
    weights: tuple[float, ...]
    moment_cost: float
    optimum_lower: float


def allocate(compatibility, costs, second_moment_coefficients):
    """Minimize a cost-scaled second moment on a declared path model.

    A path's coefficient includes its environmental probability, squared
    candidate-minus-reference propensity, and bounded payout second moment.
    Compatibility records replay probabilities for the candidate loggers.
    Return None if a positive contrast coefficient has no logging support.
    """
    replay, costs, coefficients = (np.asarray(values, dtype=float)
                                    for values in (compatibility, costs, second_moment_coefficients))
    if (replay.ndim != 2 or not replay.size or costs.shape != (replay.shape[1],)
            or coefficients.shape != (replay.shape[0],) or not np.all((0. <= replay) & (replay <= 1.))
            or not np.all(np.isfinite(costs) & (costs > 0.))
            or not np.all(np.isfinite(coefficients) & (coefficients >= 0.))):
        raise ValueError('provide aligned path propensities, positive costs and nonnegative moments')
    relevant = coefficients > 0.
    count = replay.shape[1]
    if not np.any(relevant):
        return ContrastDesign((1. / count,) * count, 0., 0.)
    design = replay[relevant] / costs
    weights = coefficients[relevant]
    if np.any(np.max(design, axis=1) == 0.):
        return None

    normalization = float(weights.sum())
    weights = weights / normalization
    start = np.full(count, 1. / count)

    def support(mixture):
        return np.maximum(design @ mixture, np.finfo(float).eps)

    def objective(mixture):
        return float(np.sum(weights / support(mixture)))

    def gradient(mixture):
        return -(weights / support(mixture) ** 2) @ design

    answer = minimize(objective, start, jac=gradient, method='SLSQP', bounds=[(0., 1.)] * count,
                      constraints=[dict(type='eq', fun=lambda mixture: mixture.sum() - 1.,
                                        jac=lambda mixture: np.ones(count))],
                      options=dict(ftol=1e-12, maxiter=500))
    fraction = np.maximum(answer.x, 0.) if answer.success else start
    fraction /= fraction.sum()
    probability = design @ fraction
    if not np.all(probability > 0.) or objective(fraction) > objective(start):
        fraction = start
        probability = design @ fraction
    value = float(np.sum(weights / probability))
    direction = -(weights / probability ** 2) @ design
    lower = max(0., min(value, value + float(direction.min() - direction @ fraction)))
    episode_weights = fraction / costs
    episode_weights /= episode_weights.sum()
    return ContrastDesign(tuple(episode_weights.tolist()), normalization * value, normalization * lower)
