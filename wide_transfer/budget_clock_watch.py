"""Monitor returns with onset weights on both requests and charged interactions."""

from unittest.mock import patch

import numpy as np

from wide_transfer import acquired_event_study as service
from wide_transfer import persistent_event_recovery as recovery
from wide_transfer import persistent_event_recovery_development as lifecycle_runs
from wide_transfer import recurrent_failure_budget_development as lifecycle
from wide_transfer.monitored_composition_transfer import MONITOR_TAIL, TOTAL
from wide_transfer.recurrent_service_online import LeaseMonitor


BASE_RUN, BASE_VERIFY = service.run, lifecycle_runs.verify_receipt


class ChargedPrior:
    """Use the recorded request start to advance the interaction-clock prior."""

    def __init__(self, initial, anchor):
        self.anchor = anchor
        self.cursor = initial-1
        self.mass = TOTAL-initial+1
        self.requests = recovery.CumulativeReturn(anchor)
        self.clock_wealth = np.zeros_like(recovery.BET_FRACTIONS)

    def add(self, start, raw):
        if not self.cursor < start < TOTAL:
            raise ValueError('monitor positions must strictly increase within the lease')
        self.requests.add(raw)
        bets = recovery.BET_FRACTIONS
        factor = 1-bets+bets*(1-raw)/(1-self.anchor)
        self.clock_wealth = (self.clock_wealth+(start-self.cursor)/self.mass)*factor
        self.cursor = start
        request = float(self.requests.wealth.mean())+1/(self.requests.requests+1)
        clock = float(self.clock_wealth.mean())+(TOTAL-start)/self.mass
        return (request+clock)/2 >= 1/MONITOR_TAIL


class ClockBoundReturn:
    def __init__(self, release, anchor, request_start):
        self.prior = ChargedPrior(release, anchor)
        self.request_start = request_start

    def add(self, value):
        return self.prior.add(self.request_start(), value)


def make_monitor(anchor, floor, gain_watch, release, request_start):
    monitor = LeaseMonitor(anchor, floor, gain_watch)
    monitor.absolute = ClockBoundReturn(release, anchor, request_start)
    return monitor


def run(world, reference, seed, floor, score, arm, **kwargs):
    """Use the clock at the start of the authenticated pair, before its payoff."""
    pair = lifecycle.authenticated_pair
    started = None

    def record(*args, **options):
        nonlocal started
        started = world.spent
        return pair(*args, **options)

    def attach(anchor, enforced, gain_watch):
        return make_monitor(anchor, enforced, gain_watch, world.spent, lambda: started)

    with (patch.object(recovery, 'CumulativeLeaseMonitor', attach),
          patch.object(lifecycle, 'authenticated_pair', record)):
        receipt = BASE_RUN(world, reference, seed, floor, score, arm, **kwargs)
    if not receipt['refused']:
        receipt['charged_watch'] = True
    return receipt


def verify_receipt(receipt, capability, floor, cap, seed, risks, after_loss):
    if not receipt.get('charged_watch'):
        return BASE_VERIFY(receipt, capability, floor, cap, seed, risks, after_loss)
    released = iter(time for time, _, _ in receipt['service'])
    raw = {start: value for start, _, _, _, value, _ in receipt['monitored']}
    ordinary = capability.catalogue.ordinary
    eligible = iter(start for start, _, _, mode, checks in receipt['reset_receipts']
                    if mode == ordinary and all(valid for _, valid in checks) and raw[start] >= floor)

    def attach(anchor, enforced, gain_watch):
        return make_monitor(anchor, enforced, gain_watch, next(released), lambda: next(eligible))

    with patch.object(recovery, 'CumulativeLeaseMonitor', attach):
        BASE_VERIFY(receipt, capability, floor, cap, seed, risks, after_loss)
    if next(eligible, None) is not None:
        raise ValueError('every eligible ordinary monitoring reset must be replayed')
