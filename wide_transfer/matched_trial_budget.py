"""Compute the attainable intervention support under a known prefix law."""

from dataclasses import dataclass

import numpy as np

from wide_transfer.event_trial_allocation import mass


@dataclass(frozen=True)
class BudgetValue:
    uniform: float
    planned: float
    optimal: float
    unrestricted: float
    credit_upper: float


def support_budget(signatures, episodes, required=3, uniform_share=.5, priorities=None):
    """Compare policies for reaching a minimum number of actual matches.

    Each equally likely prefix is one row. Columns describe each logger's
    first executable intervention using arbitrary integer identities. Use -1
    when there is no intervention. The logger is chosen before the reset.
    Every chosen intervention credits all policies with the same identity on
    that prefix. Reset prefixes are independent.
    """
    signatures = np.asarray(signatures)
    if (signatures.ndim != 2 or not signatures.size or signatures.dtype.kind not in 'iu' or np.any(signatures < -1)
            or type(episodes) is not int or episodes < 0 or type(required) is not int or required < 1
            or not 0. <= uniform_share <= 1.):
        raise ValueError('provide a finite prefix roster and a valid support allocation budget')
    width = signatures.shape[1]
    priorities = np.ones(width) if priorities is None else np.asarray(priorities, dtype=float)
    if priorities.shape != (width,) or not np.all(np.isfinite(priorities) & (priorities >= 0.)):
        raise ValueError('provide one finite nonnegative support priority per candidate')
    state_count = (required + 1) ** width
    if state_count > 1_048_576:
        raise ValueError('the exact count-state calculation exceeds one million states')

    # A reset produces one subset of candidates credited by the chosen logger.
    compatible = (signatures[:, :, None] == signatures[:, None, :]) & (signatures[:, :, None] >= 0)
    match_probability = compatible.mean(axis=0)
    uniform_probability = match_probability.mean(axis=1)
    bits = 1 << np.arange(width, dtype=np.int64)
    masks, inverse = np.unique(compatible @ bits, return_inverse=True)
    mask_by_logger = inverse.reshape(signatures.shape).T
    outcome = np.stack([np.bincount(selected, minlength=len(masks)) for selected in mask_by_logger])
    outcome = outcome / len(signatures)

    # One digit per candidate records credits, clipped at the support threshold.
    steps = (required + 1) ** np.arange(width, dtype=np.int64)
    states = np.arange(state_count, dtype=np.int64)
    counts = states[:, None] // steps % (required + 1)
    terminal = (counts == required) @ priorities
    available = (counts < required) * steps
    transitions = states + ((masks[:, None] & bits) > 0) @ available.T

    uniform = planned = optimal = unrestricted = terminal
    for remaining in range(1, episodes + 1):
        uniform = (outcome @ uniform[transitions]).mean(axis=0)
        unrestricted = (outcome @ unrestricted[transitions]).max(axis=0)
        choices = outcome @ optimal[transitions]
        optimal = uniform_share * choices.mean(axis=0) + (1. - uniform_share) * choices.max(axis=0)
        choices = outcome @ planned[transitions]
        marginal = np.asarray([[mass(remaining - 1, required - count - 1, probability)
                                for count in range(required + 1)] for probability in uniform_probability])
        influence = marginal[np.arange(width), counts] * priorities
        scores = (influence @ match_probability).T
        average = choices.mean(axis=0)
        targeted = choices[scores.argmax(axis=0), states]
        planned = np.where(scores.max(axis=0) > 0., uniform_share * average + (1. - uniform_share) * targeted, average)

    maximum_credit = float(np.max(priorities @ match_probability))
    credit_upper = min(float(priorities.sum()), episodes * maximum_credit / required)
    return BudgetValue(float(uniform[0]), float(planned[0]), float(optimal[0]), float(unrestricted[0]), credit_upper)
