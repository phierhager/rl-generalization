"""Share first-disagreement outcomes across relative and absolute policy tests."""

from dataclasses import dataclass

from online_split_audit import lower_mean
from wide_transfer.stochastic_effects import lower_event
from wide_transfer.study import upper_binomial


@dataclass(frozen=True)
class ReplacementBounds:
    gain_lower: float
    relative_gain_lower: float
    harm_upper: float
    extra_harm_upper: float
    exposure_harm_margin: float
    approved: bool


def certify(audit, reference, *, raw_floor, gain_target, relative_target, harm_limit=.05, alpha=.05):
    """Test a scope extension against both the incumbent and the reference.

    The quota log supplies independent reset outcomes under a stable law.
    Reference outcomes come from a separate fixed collection. The exposure
    flags replay that reference on the same candidate or shared paths.
    """
    if (audit.reference_exposure is None or not reference or not 0. <= raw_floor <= 1.
            or not 0. < gain_target <= 1. or not 0. < relative_target <= 1.
            or not 0. < alpha < 1. or not 0. < harm_limit < 1. or audit.resets < 1
            or len(audit.shared) + audit.disagreements != audit.resets
            or len(audit.candidate) + len(audit.incumbent) > audit.disagreements):
        raise ValueError('provide complete quota outcomes and independent reference returns')
    shared, candidate, incumbent = audit.shared, audit.candidate, audit.incumbent
    if (any(not 0. <= value <= 1. for group in (reference, shared, candidate, incumbent) for value in group)
            or any(len(flags) != len(returns) or any(type(flag) is not bool for flag in flags)
                   for flags, returns in zip(audit.reference_exposure, (shared, candidate), strict=True))):
        raise ValueError('reference disagreement flags must match bounded raw outcomes')
    tail = alpha / 10
    low = lower_event(audit.disagreements, audit.resets, tail)
    high = upper_binomial(audit.disagreements, audit.resets, tail)

    def lower(values):
        return lower_mean(values, tail) if values else 0.

    def upper(values):
        return 1. - lower([1. - value for value in values])

    def loss_upper(values):
        return upper_binomial(sum(value < raw_floor for value in values), len(values), tail) if values else 1.

    def combine(before, after, bound):
        return bound((1. - chance) * before + chance * after for chance in (low, high))

    candidate_lower = lower(candidate)
    absolute = combine(lower(shared), candidate_lower, min) - upper(reference)
    relative = combine(0., candidate_lower - upper(incumbent), min)
    extra = loss_upper(candidate)
    harm = combine(loss_upper(shared), extra, max)
    margins = []
    for returns, flags in zip((shared, candidate), audit.reference_exposure, strict=True):
        normalized = [harm_limit + changed * ((value < raw_floor) - harm_limit)
                      for value, changed in zip(returns, flags, strict=True)]
        margins.append(upper(normalized) - harm_limit)
    margin = combine(*margins, max)
    return ReplacementBounds(absolute, relative, harm, extra, margin,
                             audit.complete and absolute >= gain_target and relative >= relative_target
                             and max(harm, extra) <= harm_limit and margin <= 0.)
