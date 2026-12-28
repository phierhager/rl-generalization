"""Certify a context-dependent release at a policy's first disagreement."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog

from online_split_audit import lower_mean
from wide_transfer.conditional_decision_risk import risk_margin
from wide_transfer.offline_displacement import PolicyBounds
from wide_transfer.stochastic_effects import lower_event
from wide_transfer.study import upper_binomial


@dataclass(frozen=True)
class ContextualRelease:
    probabilities: dict
    bounds: dict
    gain_lower: float
    displacement_lower: float
    episode_harm_upper: float
    conditional_harm_upper: float | None
    certified: bool


def _conditional_upper(weights, lower, upper, harm):
    """Maximize the conditional harm ratio over the same exposure intervals."""
    if not np.any(weights):
        return None
    initial, width = weights * lower, weights * (upper - lower)
    order = np.argsort(-harm)
    denominators = initial.sum() + np.r_[0., np.cumsum(width[order])]
    numerators = initial @ harm + np.r_[0., np.cumsum((width * harm)[order])]
    return float(np.max(numerators / denominators))


def select_contextual(audits, trials, *, reference_harm_upper, harm_below, gain_target, risk_limit, alpha):
    """Maximize certified displacement from randomized complete continuations.

    Each reset in the independent audit reaches at most one context, observed
    on the shared history at first disagreement. The observed context and the
    two continuation policies are fixed before auditing. A context's audit is
    a pair of candidate and reference returns from independent branch coins
    on those histories. The total includes resets with no disagreement.
    A context needs evidence of positive conditional gain before it can use
    the candidate. The mixture then controls overall and deployment harm.
    """
    if (not audits or type(trials) is not int or trials < 1 or not 0 < alpha < 1
            or not 0 < gain_target <= 1 or not 0 <= reference_harm_upper <= risk_limit < 1 or not 0 < risk_limit
            or not 0 <= harm_below <= 1):
        raise ValueError("provide a fixed contextual audit with valid gain and harm limits")
    tail = alpha / (5 * len(audits))
    bounds, eligible, conditional = {}, [], []
    total = 0
    for context, (candidate, reference) in audits.items():
        candidate, reference = (np.asarray(sample, dtype=float) for sample in (candidate, reference))
        if any(sample.ndim != 1 or not np.all((sample >= 0) & (sample <= 1)) for sample in (candidate, reference)):
            raise ValueError("contextual continuations must have complete bounded returns")
        triggered = candidate.size + reference.size
        total += triggered
        if total > trials:
            raise ValueError("a reset can contribute to at most one first disagreement")
        low = lower_event(triggered, trials, tail)
        high = upper_binomial(triggered, trials, tail)
        candidate_low = lower_mean(candidate, tail) if candidate.size else 0.
        reference_high = 1. - lower_mean(1. - reference, tail) if reference.size else 1.
        advantage = candidate_low - reference_high
        losses = upper_binomial(int(np.count_nonzero(candidate < harm_below)), candidate.size, tail)
        harm = losses if losses is not None else 1.
        joint = high * harm
        bounds[context] = PolicyBounds(min(low * advantage, high * advantage), joint, low, high)
        eligible.append(bool(candidate.size and reference.size and advantage > 0.))
        conditional.append(harm)

    gains = np.asarray([bound.gain_lower for bound in bounds.values()])
    exposures = np.asarray([bound.disagreement_lower for bound in bounds.values()])
    exposure_upper = np.asarray([bound.disagreement_upper for bound in bounds.values()])
    conditional = np.asarray(conditional)
    joint_harm = np.asarray([bound.episode_harm_upper for bound in bounds.values()])
    constraints = np.vstack((-gains, joint_harm, risk_margin(exposures, exposure_upper, conditional, risk_limit)))
    limits = [-gain_target, risk_limit - reference_harm_upper, 0.]
    solution = linprog(-exposures, A_ub=constraints, b_ub=limits,
                       bounds=[(0., float(supported)) for supported in eligible], method="highs")
    if not solution.success and solution.status != 2:
        raise ValueError(f"the contextual release could not be solved: {solution.message}")
    weights = solution.x if solution.success else np.zeros(len(bounds))
    gain = float(gains @ weights)
    displacement = float(exposures @ weights)
    joint = float(joint_harm @ weights)
    return ContextualRelease(dict(zip(bounds, weights.tolist(), strict=True)), bounds, gain, displacement,
                             min(1., reference_harm_upper + joint),
                             _conditional_upper(weights, exposures, exposure_upper, conditional), solution.success)
