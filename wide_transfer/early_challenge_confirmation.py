"""Confirm a protected control with the option to stop before 32 pairs."""

from collections import defaultdict
from dataclasses import dataclass, field
from functools import cache

from scipy.stats import binom


MAX_PAIRS = 32
EARLY_ALLOWANCE = .004
FINAL_ALLOWANCE = .016
BETS = ((.30, .75), (.35, .94), (.35, 1.))


def _evidence(increased, decreased):
    return sum(weight * (2. * alternative) ** increased * (2. * (1. - alternative)) ** decreased
               for weight, alternative in BETS)


@cache
def _fixed_accept(increased, decreased):
    return bool(binom.sf(increased - 1, increased + decreased, .5) <= FINAL_ALLOWANCE)


def _decision(pairs, increased, decreased):
    if pairs == MAX_PAIRS:
        return _fixed_accept(increased, decreased)
    if _evidence(increased, decreased) >= 1. / EARLY_ALLOWANCE:
        return True
    # Each additional challenge-only loss improves both tests. Even the
    # strongest possible suffix cannot pass once both tests are unreachable.
    best = increased + MAX_PAIRS - pairs
    if _evidence(best - 1, decreased) < 1. / EARLY_ALLOWANCE and not _fixed_accept(best, decreased):
        return False
    return None


@dataclass
class Confirmation:
    """Use independent, protected pairs on a control fixed before confirmation."""

    pairs: int = field(init=False, default=0)
    increased: int = field(init=False, default=0)
    decreased: int = field(init=False, default=0)
    supported: bool | None = field(init=False, default=None)

    def add(self, ordinary_loss, challenge_loss):
        if self.supported is not None or type(ordinary_loss) is not bool or type(challenge_loss) is not bool:
            raise ValueError("add binary paired outcomes to an open confirmation")
        self.pairs += 1
        self.increased += challenge_loss and not ordinary_loss
        self.decreased += ordinary_loss and not challenge_loss
        self.supported = _decision(self.pairs, self.increased, self.decreased)
        return self.supported


def operating_characteristics(ordinary_risk, challenge_risk):
    """Compute exact approval probability and mean pairs at independent reset risks."""
    if not 0. <= ordinary_risk <= 1. or not 0. <= challenge_risk <= 1.:
        raise ValueError("provide binary-event probabilities")
    increased = challenge_risk * (1. - ordinary_risk)
    decreased = ordinary_risk * (1. - challenge_risk)
    concordant = ordinary_risk * challenge_risk + (1. - ordinary_risk) * (1. - challenge_risk)
    changes = ((1, 0, increased), (0, 1, decreased), (0, 0, concordant))
    active = {(0, 0): 1.}
    approved = pairs_used = 0.
    for pairs in range(1, MAX_PAIRS + 1):
        remaining = defaultdict(float)
        for (first, second), mass in active.items():
            for inc, dec, rate in changes:
                if not rate:
                    continue
                updated = first + inc, second + dec
                decision = _decision(pairs, *updated)
                chance = mass * rate
                if decision is None:
                    remaining[updated] += chance
                else:
                    pairs_used += chance * pairs
                    approved += chance * bool(decision)
        active = remaining
    return approved, pairs_used
