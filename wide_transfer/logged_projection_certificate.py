"""Validate a candidate's projected return contrast from known logged propensities."""

from dataclasses import dataclass
from math import log, sqrt

import numpy as np


@dataclass(frozen=True)
class GainBound:
    predicted: float
    prediction_radius: float
    resolved_error: float
    resolved_radius: float
    residual_rms: float
    sensitivity: float
    lower: float
    upper: float


def gain_bound(payouts, forecasts, ratios, features, projection, *,
               ratio_bound, feature_bounds, residual_ratio_bound=None, alpha=.05):
    """Require a frozen policy pair, forecast and projection before independent validation."""
    payouts, forecasts, ratios, features, projection, feature_bounds = (
        np.asarray(values, dtype=float)
        for values in (payouts, forecasts, ratios, features, projection, feature_bounds)
    )
    if (payouts.ndim != 1 or not payouts.size or not forecasts.shape == ratios.shape == payouts.shape
            or projection.ndim != 1 or feature_bounds.shape != projection.shape
            or features.shape != (payouts.size, projection.size)):
        raise ValueError('provide one bounded payoff, forecast, contrast weight and feature row per trajectory')
    if (not 0. < alpha < 1. or not np.isfinite(ratio_bound) or ratio_bound < 0.
            or not np.all(np.isfinite(projection)) or not np.all(np.isfinite(feature_bounds))
            or np.any(feature_bounds < 0.) or not np.all((0. <= payouts) & (payouts <= 1.))
            or not np.all((0. <= forecasts) & (forecasts <= 1.))
            or not np.all(abs(ratios) <= ratio_bound) or not np.all(abs(features) <= feature_bounds)):
        raise ValueError('independently justified range bounds must cover every logged value')

    remainder = ratios - features @ projection
    remainder_bound = float(ratio_bound + abs(projection) @ feature_bounds)
    if residual_ratio_bound is not None:
        if not np.isfinite(residual_ratio_bound) or residual_ratio_bound < 0.:
            raise ValueError('the supplied contrast remainder bound must be finite and nonnegative')
        remainder_bound = min(remainder_bound, residual_ratio_bound)
    if not np.isfinite(remainder_bound) or not np.all(abs(remainder) <= remainder_bound):
        raise ValueError('the contrast remainder exceeds its independently justified range')

    residual = payouts - forecasts
    size = payouts.size
    split = alpha / 4.
    radius = sqrt(log(2. / split) / (2. * size))
    forecast_gain = float(np.mean(ratios * forecasts))
    prediction_radius = 2. * ratio_bound * radius
    projected = features @ projection
    resolved = float(np.mean(projected * residual))
    resolution_radius = float(2. * (abs(projection) @ feature_bounds) * radius)
    square_radius = sqrt(log(1. / split) / (2. * size))
    rms = sqrt(min(1., float(np.mean(residual ** 2)) + square_radius))
    sensitivity = sqrt(min(remainder_bound ** 2, float(np.mean(remainder ** 2)) + remainder_bound ** 2 * square_radius))
    budget = prediction_radius + resolution_radius + rms * sensitivity
    guess = forecast_gain + resolved
    lower, upper = max(-1., guess - budget), min(1., guess + budget)
    if lower > upper:
        raise ValueError('the validated estimate is incompatible with bounded policy returns')
    return GainBound(forecast_gain, prediction_radius, resolved, resolution_radius, rms,
                     sensitivity, lower, upper)
