"""Test an oracle-gain target with matched instance-specific value brackets."""

from dataclasses import dataclass

import numpy as np

from online_split_audit import lower_mean


@dataclass(frozen=True)
class OracleBracket:
    feasible_gain_lower: float
    target_margin_lower: float
    target_margin_upper: float

    @property
    def certified(self):
        return self.feasible_gain_lower > 0 and self.target_margin_lower >= 0

    @property
    def shortfall(self):
        return self.target_margin_upper < 0


def compare(payouts, feasible, upper, reference, target, tail):
    """Bound the mean target margin on independent matched instances.

    Feasible and upper bracket the full-information return under the same
    commands, payoff law, and horizon on each instance. Tail is the error
    allowance per mean bound; uncertainty in the supplied brackets needs its
    own allocation. Payouts may be below the deterministic reference.
    """
    payouts, feasible, upper = (np.asarray(column, dtype=float) for column in (payouts, feasible, upper))
    if payouts.ndim != 1 or not payouts.size or payouts.shape != feasible.shape or payouts.shape != upper.shape:
        raise ValueError("provide one oracle bracket per matched payout")
    if not (0 <= reference < 1 and 0 < target <= 1 and 0 < tail < 1
            and np.all((0 <= payouts) & (payouts <= 1))
            and np.all((reference <= feasible) & (feasible <= upper) & (upper <= 1))):
        raise ValueError("payouts and oracle brackets must obey the registered payoff range")

    width = 1 - reference
    span = 1 + target * width
    offset = reference + target * width
    lower_margins = (payouts - target * (upper - reference) + target * width) / span
    upper_margins = (payouts - target * (feasible - reference) + target * width) / span
    return OracleBracket(width * lower_mean((feasible - reference) / width, tail),
                         span * lower_mean(lower_margins, tail) - offset,
                         span * (1 - lower_mean(1 - upper_margins, tail)) - offset)
