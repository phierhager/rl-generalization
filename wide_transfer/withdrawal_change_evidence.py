"""Monitor a binary outcome against the common-rate law that generated its audit."""

from math import log

import numpy as np
from scipy.special import betaln, logsumexp, xlogy

from wide_transfer.scope_shift_monitor import MONITOR_TAIL, START_EVERY


def marginal(events, trials):
    return betaln(events + .5, trials - events + .5) - betaln(.5, .5)


class WithdrawalChangeEvidence:
    """Compare pooled Bernoulli likelihood with a mixture over possible change times.

    Audit and monitoring outcomes must have the same constant conditional
    withdrawal rate under the null. The audit may end at a stopping time.
    Every candidate monitor start is scheduled before its next outcome.
    """

    def __init__(self, audit, alpha=MONITOR_TAIL):
        if not 0 < alpha < 1 or not 0 <= audit.withdrawals <= audit.trials:
            raise ValueError('supply the audit counts and a valid monitoring error allowance')
        self.trials, self.events = audit.trials, audit.withdrawals
        self.monitored = 0
        self.threshold = -log(alpha)
        self.starts = [(self.events, self.trials)]
        self.log_evidence = 0.

    def add(self, withdrawn):
        if type(withdrawn) is not bool:
            raise ValueError('provide one complete candidate withdrawal outcome')
        self.events += withdrawn
        self.trials += 1
        self.monitored += 1
        before_events, before_trials = np.asarray(self.starts).T
        after_events, after_trials = self.events - before_events, self.trials - before_trials
        branch = np.arange(1, len(self.starts) + 1)
        switched = (marginal(before_events, before_trials) + marginal(after_events, after_trials)
                    - np.log(branch * (branch + 1)))
        pending = marginal(self.events, self.trials) - log(len(self.starts) + 1)
        common_rate = self.events / self.trials
        maximum = xlogy(self.events, common_rate) + xlogy(self.trials - self.events, 1. - common_rate)
        # A fall in exits need not withdraw a policy. Omitting these branches preserves the bound.
        rising = after_events * before_trials > before_events * after_trials
        self.log_evidence = float(logsumexp(np.append(switched[rising], pending)) - maximum)
        if self.monitored % START_EVERY == 0:
            self.starts.append((self.events, self.trials))
        return self.log_evidence >= self.threshold
