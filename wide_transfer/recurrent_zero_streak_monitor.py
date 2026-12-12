"""Calibrate withdrawal after consecutive no-gain service requests."""

from contextlib import contextmanager
from math import ceil, log, log1p
from unittest.mock import patch

from wide_transfer import recurrent_failure_budget_development as service
from wide_transfer import recurrent_failure_budget_receipts as receipts
from wide_transfer.monitored_composition_transfer import TOTAL
from wide_transfer.recurrent_option_online import ATTEMPTS, GAIN_RESERVE
from wide_transfer.recurrent_service_online import LeaseMonitor, NO_GAIN_REQUESTS
from wide_transfer.study import upper_binomial


ALARM_BUDGET = .05
MAX_REQUESTS = TOTAL//2
RATE_TAIL = ALARM_BUDGET/(2*ATTEMPTS)
STREAK_TAIL = ALARM_BUDGET/(2*ATTEMPTS*MAX_REQUESTS)


def calibrated_limit(audit, capability, floor):
    mode = capability.catalogue.ordinary
    values = [payout for selected, payout, _, verified in audit['entry_evidence'] if selected == mode and verified]
    if len(values) != GAIN_RESERVE:
        raise ValueError('zero-streak calibration requires the complete authenticated ordinary entry sample')
    zero = sum(value <= floor for value in values)
    zero_upper = upper_binomial(zero, len(values), RATE_TAIL)
    limit = MAX_REQUESTS+1 if zero_upper >= 1. else ceil(log(STREAK_TAIL)/log1p(zero_upper-1.))
    return max(NO_GAIN_REQUESTS, min(MAX_REQUESTS+1, limit))


class CalibratedMonitor(LeaseMonitor):
    def __init__(self, anchor, floor, gain_watch, limit):
        super().__init__(anchor, floor, gain_watch)
        self.limit = limit

    def alarm(self, candidate, baseline):
        cause = super().alarm(candidate, baseline)
        return None if cause == 'no_recent_gain' and self.zero_gain < self.limit else cause


@contextmanager
def recalibrated_service():
    original_admission = service.short_admission
    limits = []

    def admit(native, checked, reference, capability, proposal, floor, score, seed, **options):
        active, audit = original_admission(native, checked, reference, capability, proposal, floor, score, seed, **options)
        if active is not None:
            limit = calibrated_limit(audit, capability, floor)
            limits.append(limit)
            audit = dict(audit, zero_streak_limit=limit)
        return active, audit

    def monitor(anchor, floor, gain_watch):
        return CalibratedMonitor(anchor, floor, gain_watch, limits.pop(0))

    with patch.object(service, 'short_admission', admit), patch.object(service, 'LeaseMonitor', monitor):
        yield
    if limits:
        raise ValueError('an approved calibration must have been attached to its own monitor')


def verify(receipt, capability, floor, cap, seed, risks, after_loss):
    approved = [a['audit'] for a in receipt.get('attempts', ()) if a['approved']]
    limits = [audit.get('zero_streak_limit') for audit in approved]
    if any(limit is not None for limit in limits):
        if limits != [calibrated_limit(audit, capability, floor) for audit in approved]:
            raise ValueError('every calibrated release must record its independently reproducible zero-streak limit')
        pending = iter(limits)

        def monitor(anchor, floor, gain_watch):
            return CalibratedMonitor(anchor, floor, gain_watch, next(pending))

        with patch.object(receipts, 'LeaseMonitor', monitor):
            receipts.verify(receipt, capability, floor, cap, seed, risks, after_loss)
    else:
        receipts.verify(receipt, capability, floor, cap, seed, risks, after_loss)
