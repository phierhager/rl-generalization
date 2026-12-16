"""Certify a policy replacement when its incumbent can have raw losses."""

from dataclasses import dataclass

from online_split_audit import lower_mean
from wide_transfer.stochastic_effects import lower_event
from wide_transfer.study import upper_binomial


@dataclass(frozen=True)
class SwitchBounds:
    disagreement_lower: float
    disagreement_upper: float
    gain_lower: float
    changed_harm_upper: float
    shared_harm_upper: float
    harm_upper: float
    approved: bool


def certify(records, *, raw_floor, gain_target, harm_limit=.05, alpha=.05):
    """Score fixed randomized policies in a stable law with independent resets.

    Records mark whether the candidate branch was assigned, whether the policies
    first disagreed on the executed history, and its bounded raw value. Shared
    paths use either randomized assignment. The harm on those paths can be
    positive, even if the proposed policy improves the decisions it changes.
    """
    records = tuple(records)
    if any(type(item.candidate) is not bool or type(item.disagreement) is not bool for item in records):
        raise ValueError('provide bounded raw outcomes from an independently randomized policy comparison')
    shared = [item.value for item in records if not item.disagreement]
    candidate = [item.value for item in records if item.disagreement and item.candidate]
    incumbent = [item.value for item in records if item.disagreement and not item.candidate]
    offered = [item.value for item in records if item.candidate]
    return _estimate(len(records), len(candidate) + len(incumbent), shared, candidate, incumbent, offered,
                     raw_floor=raw_floor, gain_target=gain_target, harm_limit=harm_limit, alpha=alpha)


def certify_quota(audit, *, raw_floor, gain_target, harm_limit=.05, alpha=.05):
    """Test outcomes collected with an order consumed only at disagreement."""
    return _estimate(audit.resets, audit.disagreements, audit.shared, audit.candidate, audit.incumbent, None,
                     raw_floor=raw_floor, gain_target=gain_target, harm_limit=harm_limit, alpha=alpha,
                     complete=audit.complete)


def _estimate(resets, exposed, shared, candidate, incumbent, offered, *, raw_floor,
              gain_target, harm_limit, alpha, complete=True):
    if (type(resets) is not int or type(exposed) is not int or resets < 1 or resets != len(shared) + exposed
            or len(candidate) + len(incumbent) > exposed or not 0. <= raw_floor <= 1. or not 0. < gain_target <= 1.
            or not 0. < harm_limit < 1. or not 0. < alpha < 1.
            or any(not 0. <= value <= 1. for group in (shared, candidate, incumbent, offered or ()) for value in group)):
        raise ValueError('provide bounded raw outcomes from a complete comparison')
    tail = alpha / (6 + int(offered is not None))
    low = lower_event(exposed, resets, tail)
    high = upper_binomial(exposed, resets, tail)
    advantage = (lower_mean(candidate, tail) if candidate else 0.) + (
        lower_mean([1. - value for value in incumbent], tail) if incumbent else 0.) - 1.
    gain = min(low * advantage, high * advantage)

    def loss_upper(values):
        return upper_binomial(sum(value < raw_floor for value in values), len(values), tail) if values else 1.

    changed, common = loss_upper(candidate), loss_upper(shared)
    mixture = max(q * changed + (1. - q) * common for q in (low, high))
    harm = min(mixture, loss_upper(offered)) if offered is not None else mixture
    return SwitchBounds(low, high, gain, changed, common, harm,
                        complete and gain >= gain_target and max(changed, harm) <= harm_limit)
