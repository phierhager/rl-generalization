"""Simultaneous return-error bounds for frozen features on a known finite logging law."""

from dataclasses import dataclass
from math import log, sqrt

import numpy as np


def probability(values):
    result = np.asarray(values, dtype=float)
    if (result.ndim != 1 or not result.size or not np.all(np.isfinite(result))
            or np.any(result < 0.) or not np.isclose(result.sum(), 1., rtol=0., atol=1e-12)):
        raise ValueError('provide probabilities over the common trajectory space')
    return result


@dataclass(frozen=True)
class Evidence:
    factual: np.ndarray
    model: np.ndarray
    basis: np.ndarray
    coefficients_lower: np.ndarray
    coefficients_upper: np.ndarray
    residual_rms: float


def validate(logging, forecast, features, indices, payouts, alpha=.05):
    """Fit no features or forecasts on the independent validation trajectories."""
    factual = probability(logging)
    model, features = np.asarray(forecast, dtype=float), np.asarray(features, dtype=float)
    indices, payouts = np.asarray(indices), np.asarray(payouts, dtype=float)
    if (model.shape != factual.shape or not np.all((0. <= model) & (model <= 1.)) or features.ndim != 2
            or features.shape[0] != factual.size or not np.all(np.isfinite(features))):
        raise ValueError('each trajectory requires a bounded prediction and fixed finite features')
    if (not 0 < alpha < 1 or indices.ndim != 1 or not indices.size or indices.dtype.kind not in 'iu'
            or indices.shape != payouts.shape or np.any((indices < 0) | (indices >= factual.size))
            or not np.all((0. <= payouts) & (payouts <= 1.)) or np.any(factual[indices] == 0.)):
        raise ValueError('provide independent bounded payouts from supported trajectories')

    support = factual > 0.
    root_weights = np.sqrt(factual[support])
    orthogonal, singular_values, _ = np.linalg.svd(root_weights[:, None] * features[support], full_matrices=False)
    rank = (np.count_nonzero(singular_values > np.finfo(float).eps * max(features.shape) * singular_values[0])
            if singular_values.size else 0)
    basis = np.zeros((factual.size, rank))
    basis[support] = orthogonal[:, :rank] / root_weights[:, None]

    observations = payouts - model[indices]
    observed_square = float(np.mean(observations ** 2))
    total_square_upper = min(1., observed_square + sqrt(log(2. / alpha) / (2. * len(payouts))))
    lower, upper = np.zeros(rank), np.zeros(rank)
    if rank:
        measured = np.mean(basis[indices] * observations[:, None], axis=0)
        limits = basis[support] * (-model[support, None]), basis[support] * (1. - model[support, None])
        widths = np.maximum(*limits).max(axis=0) - np.minimum(*limits).min(axis=0)
        radius = widths * sqrt(log(4. * rank / alpha) / (2. * len(payouts)))
        lower, upper = measured - radius, measured + radius
    definite = np.maximum(np.maximum(lower, -upper), 0.)
    residual_variance = total_square_upper - float(definite @ definite)
    if residual_variance < -1e-12:
        raise ValueError('the validated coefficient and residual bounds are incompatible')
    factual, model = factual.copy(), model.copy()
    for array in (factual, model, basis, lower, upper):
        array.setflags(write=False)
    return Evidence(factual, model, basis, lower, upper, sqrt(max(0., residual_variance)))


def gain_interval(evidence, policy, reference):
    """Apply the same evidence to any proposed and reference trajectory laws."""
    policy, reference = probability(policy), probability(reference)
    factual = evidence.factual
    if policy.shape != factual.shape or reference.shape != factual.shape:
        raise ValueError('the policy and reference must share the logging space')
    change = policy - reference
    support = factual > 0.
    direction = change @ evidence.basis
    squared = np.sum(change[support] ** 2 / factual[support]) - direction @ direction
    unexplained = evidence.residual_rms * sqrt(max(0., float(squared)))
    resolved = direction * evidence.coefficients_lower, direction * evidence.coefficients_upper
    nominal = float(change[support] @ evidence.model[support])
    missing = change[~support]
    lower = nominal + np.minimum(*resolved).sum() - unexplained + np.minimum(missing, 0.).sum()
    upper = nominal + np.maximum(*resolved).sum() + unexplained + np.maximum(missing, 0.).sum()
    variation = np.maximum(change, 0.).sum()
    lower, upper = float(max(-variation, lower)), float(min(variation, upper))
    if lower > upper + 1e-12:
        raise ValueError('the projected return evidence is incompatible with its payoff range')
    return min(lower, upper), max(lower, upper)
