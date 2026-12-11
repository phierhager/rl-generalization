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
    if (not records or not 0. <= raw_floor <= 1. or not 0. < gain_target <= 1.
            or not 0. < harm_limit < 1. or not 0. < alpha < 1.
            or any(type(item.candidate) is not bool or type(item.disagreement) is not bool or not 0. <= item.value <= 1.
                   for item in records)):
        raise ValueError('provide bounded raw outcomes from an independently randomized policy comparison')

    tail = alpha / 7
    shared = [item.value for item in records if not item.disagreement]
    candidate = [item.value for item in records if item.disagreement and item.candidate]
    incumbent = [item.value for item in records if item.disagreement and not item.candidate]
    offered = [item.value for item in records if item.candidate]
    exposed = len(candidate) + len(incumbent)
    low = lower_event(exposed, len(records), tail)
    high = upper_binomial(exposed, len(records), tail)
    advantage = (lower_mean(candidate, tail) if candidate else 0.) + (
        lower_mean([1. - value for value in incumbent], tail) if incumbent else 0.) - 1.
    gain = min(low * advantage, high * advantage)

    def loss_upper(values):
        return upper_binomial(sum(value < raw_floor for value in values), len(values), tail) if values else 1.

    changed, common = loss_upper(candidate), loss_upper(shared)
    mixture = max(q * changed + (1. - q) * common for q in (low, high))
    harm = min(mixture, loss_upper(offered))
    return SwitchBounds(low, high, gain, changed, common, harm,
                        gain >= gain_target and max(changed, harm) <= harm_limit)
