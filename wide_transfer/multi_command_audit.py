"""Certify several public one-decision policies from one randomized command log."""

from dataclasses import dataclass

import numpy as np

from online_split_audit import lower_mean
from wide_transfer.conditional_decision_risk import maximize_disagreement
from wide_transfer.stochastic_effects import lower_event
from wide_transfer.study import upper_binomial


@dataclass(frozen=True)
class Bounds:
    gain_lower: float
    exposure_lower: float
    exposure_upper: float
    conditional_harm_upper: float
    candidate_returns: int
    reference_returns: int


@dataclass(frozen=True)
class Selection:
    policies: tuple[str, ...]
    probabilities: tuple[float, ...]
    proposal_bounds: tuple[Bounds, ...]
    certified: bool


def choose(payouts, assigned, reached, reference, policies, *, commands, harm_below, min_gain, risk, alpha=.05):
    """Optimize deployment from independent, uniformly assigned complete episodes.

    Branch zero follows the certified safe reference, and branches one through
    commands replace one command at the common slot. All branches use the
    reference after the slot. The assignment is independent of the entire
    common prefix, including reaching the slot. Provide each frozen candidate's
    command at each logged public history. Zero requests the reference there.
    A reference command outside the experimental catalogue also has label zero.
    The verified reference has no raw losses below harm_below.
    """
    payouts, assigned, reached, reference = (np.asarray(values) for values in (payouts, assigned, reached, reference))
    if (payouts.ndim != 1 or not payouts.size or not np.all((0 <= payouts) & (payouts <= 1))
            or reached.shape != payouts.shape or reached.dtype != np.dtype(bool)
            or type(commands) is not int or commands < 1 or not policies or "reference" in policies
            or not 0 <= harm_below <= 1 or not 0 < min_gain <= 1 or not 0 < risk < 1 or not 0 < alpha < 1):
        raise ValueError("provide a complete uniform audit and valid gain and raw risk targets")

    def valid(labels):
        return labels.shape == payouts.shape and labels.dtype.kind in "iu" and np.all((0 <= labels) & (labels <= commands))

    if not valid(assigned) or not valid(reference):
        raise ValueError("assigned and reference commands must use the registered catalogue")
    followed_reference = (assigned == 0) | ~reached | (assigned == reference)
    if np.any(followed_reference & (payouts < harm_below)):
        raise ValueError("the assigned commands or observed reference violate the audit contract")
    tail = alpha / (5 * len(policies))
    bounds = []
    for proposal in policies.values():
        proposal = np.asarray(proposal)
        if not valid(proposal):
            raise ValueError("each policy must request an audited command or the reference on every logged history")
        differs = reached & (proposal != 0) & (proposal != reference)
        exposed = int(np.count_nonzero(differs))
        lower = lower_event(exposed, len(payouts), tail)
        upper = upper_binomial(exposed, len(payouts), tail)
        candidate = payouts[differs & (assigned == proposal)]
        baseline = payouts[differs & (assigned == 0)]
        conditional = upper_binomial(int(np.count_nonzero(candidate < harm_below)), len(candidate), tail)
        gain = (lower_mean(candidate, tail) + lower_mean(1. - baseline, tail) - 1.) if len(candidate) and len(baseline) else -1.
        bounds.append(Bounds(min(lower * gain, upper * gain), lower, upper,
                             1. if conditional is None else conditional, len(candidate), len(baseline)))
    weights = maximize_disagreement([bound.gain_lower for bound in bounds],
                                    [bound.exposure_lower for bound in bounds],
                                    [bound.exposure_upper for bound in bounds],
                                    [bound.conditional_harm_upper for bound in bounds], min_gain, risk)
    return Selection(("reference", *policies), tuple(weights.tolist()) if weights is not None else (1., *(0. for _ in policies)),
                     tuple(bounds), weights is not None)
