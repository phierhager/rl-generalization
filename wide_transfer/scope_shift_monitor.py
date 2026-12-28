"""Detect a rise in guard withdrawals relative to its own protected audit."""

from dataclasses import dataclass
from random import Random

import numpy as np
from scipy.special import logsumexp

from wide_transfer.guarded_transfer import guarded_policy, qualify
from wide_transfer.study import upper_binomial


CALIBRATION_TAIL = .005
MONITOR_TAIL = .005
START_EVERY = 8
BET_FRACTIONS = np.array([.25, .50, .90])


@dataclass(frozen=True)
class ScopeAudit:
    trials: int
    withdrawals: int
    upper: float


def audit_scope(trials, withdrawals):
    if type(trials) is not int or type(withdrawals) is not int or not 0 <= withdrawals <= trials:
        raise ValueError('provide the exact candidate audit counts')
    upper = upper_binomial(withdrawals, trials, CALIBRATION_TAIL)
    return ScopeAudit(trials, withdrawals, upper if upper is not None else 1.)


def qualify_with_scope(world, augmented, reference, proposal, count, seed, floor, arm, score):
    """Read withdrawal events from the final frozen policy's existing audit."""
    observed = []

    def capture(trial):
        observed.append(trial)
        return score(trial)

    lease, anchor, proof = qualify(world, augmented, reference, proposal, count, seed, floor, arm, capture)
    if lease is None:
        return lease, anchor, proof, None
    audited = observed[proof['scope_episodes']:]
    if len(audited) != proof['audit_episodes']:
        raise ValueError('the protected audit did not record every final-policy trial')
    order = Random(seed)
    policy = guarded_policy(reference, lease, world.interface.horizon, arm)
    withdrawals = [policy.base.withdrawal(trial) is not None for trial in audited if order.getrandbits(1)]
    return lease, anchor, proof, audit_scope(len(withdrawals), sum(withdrawals))


class ScopeShift:
    """Use summably weighted change-time tests under a stationary upper rate."""

    def __init__(self, audit):
        self.upper = audit.upper
        self.trials = 0
        self.total = np.zeros_like(BET_FRACTIONS)
        self.starts = [self.total.copy()]

    def add(self, withdrawn):
        if type(withdrawn) is not bool:
            raise ValueError('provide one complete candidate withdrawal outcome')
        next_value = (float(withdrawn) / self.upper - 1.) * BET_FRACTIONS
        self.total += np.log1p(next_value)
        self.trials += 1
        alarm = False
        if withdrawn:
            starts = np.arange(1, len(self.starts) + 1)
            logs = logsumexp(self.total - np.stack(self.starts), axis=1) - np.log(len(BET_FRACTIONS))
            thresholds = np.log(starts * (starts + 1) / MONITOR_TAIL)
            alarm = bool(np.any(logs > thresholds))
        if self.trials % START_EVERY == 0:
            self.starts.append(self.total.copy())
        return alarm
