"""Calibrate a leased controller from independently metered ordinary outcomes."""

from unittest.mock import patch

from online_split_audit import lower_mean
from wide_transfer import budget_clock_watch as clock_watch
from wide_transfer import persistent_event_recovery as recovery
from wide_transfer import recurrent_failure_budget_development as lifecycle
from wide_transfer import sequential_readout_entry as sequential
from wide_transfer.monitored_composition_transfer import MONITOR_TAIL


CALIBRATION_TAIL = MONITOR_TAIL/2
UPDATE_EVERY = 8
RUN, VERIFY = clock_watch.run, clock_watch.verify_receipt


class PredictableReturn:
    def __init__(self, release, entry, request_start):
        self.anchor = lower_mean(entry, CALIBRATION_TAIL)
        self.prior = clock_watch.ChargedPrior(release, self.anchor)
        self.request_start = request_start
        self.service = []

    def add(self, value):
        last = len(self.service)
        if last and last % UPDATE_EVERY == 0:
            lower = lower_mean(self.service, CALIBRATION_TAIL)
            self.anchor = max(self.anchor, lower)
            self.prior.anchor = self.anchor
            self.prior.requests.anchor = self.anchor
        self.service.append(value)
        return self.prior.add(self.request_start(), value)


def run(world, reference, seed, floor, score, arm, **kwargs):
    """Keep separate calibration tails for ordinary admission and service."""
    capability = world.pressure_capability()
    if capability is None:
        return RUN(world, reference, seed, floor, score, arm, **kwargs)
    ordinary = capability.catalogue.ordinary
    observed = {}
    approval, factory = lifecycle.short_admission, clock_watch.make_monitor

    def record(*args, **options):
        active, audit = approval(*args, **options)
        if active is not None and audit.get('sequential_gain'):
            observed[audit['finish']] = [value for mode, value, _, _ in audit['entry_evidence'] if mode == ordinary]
        return active, audit

    def attach(anchor, enforced, enabled, release, request_start):
        monitor = factory(anchor, enforced, enabled, release, request_start)
        if release in observed:
            monitor.absolute = PredictableReturn(release, observed[release], request_start)
        return monitor

    with (patch.object(lifecycle, 'short_admission', record), patch.object(clock_watch, 'make_monitor', attach)):
        outcome = RUN(world, reference, seed, floor, score, arm, **kwargs)
    if not outcome['refused']:
        outcome['predictable_return_anchor'] = True
    return outcome


def verify_receipt(receipt, capability, floor, cap, seed, risks, after_loss):
    if not receipt.get('predictable_return_anchor'):
        return sequential.validate(VERIFY, receipt, capability, floor, cap, seed, risks, after_loss)
    launches = iter((clock, receipt['attempts'][index]['audit']) for clock, index, _ in receipt['service'])
    raw = {start: value for start, _, _, _, value, _ in receipt['monitored']}
    ordinary = capability.catalogue.ordinary
    eligible = iter(start for start, _, _, mode, checks in receipt['reset_receipts']
                    if mode == ordinary and all(valid for _, valid in checks) and raw[start] >= floor)

    def attach(anchor, enforced, enabled):
        release, audit = next(launches)
        monitor = clock_watch.make_monitor(anchor, enforced, enabled, release, lambda: next(eligible))
        if audit.get('sequential_gain'):
            entry = [value for mode, value, _, _ in audit['entry_evidence'] if mode == ordinary]
            monitor.absolute = PredictableReturn(release, entry, lambda: next(eligible))
        return monitor

    with patch.object(recovery, 'CumulativeLeaseMonitor', attach):
        sequential.validate(clock_watch.BASE_VERIFY, receipt, capability, floor, cap, seed, risks, after_loss)
    if next(eligible, None) is not None:
        raise ValueError('every authenticated ordinary service outcome must enter the monitor')
