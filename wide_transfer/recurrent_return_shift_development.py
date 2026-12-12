"""Compare certified-floor monitoring with a paired test of an incumbent's return decline."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from itertools import product
from math import comb
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from online_split_audit import lower_mean
from wide_transfer import recurrent_failure_budget_development as service
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.monitored_composition_transfer import MONITOR_TAIL, WATCH_BLOCK
from wide_transfer.recurrent_global_screen import surveyed_proposal
from wide_transfer.recurrent_option_evaluation import Evaluation
from wide_transfer.recurrent_option_online import GAIN_RESERVE
from wide_transfer.recurrent_prefix_choice_development import PANELS
from wide_transfer.recurrent_pressure_admission_development import short_admission
from wide_transfer.recurrent_screen_evaluation import INTERVALS
from wide_transfer.recurrent_service_online import LeaseMonitor
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.reset_role_evaluation import schedule
from wide_transfer.scope_monitor_evaluation import LAWS
from wide_transfer.triggered_audit_panel import raw_return
from wide_transfer.triggered_audit_transfer import PHASES


ARMS = 'certificate_floor', 'paired_return_decline'
NAMESPACE = 'disclosed-recurrent-return-shift'
DRAWS = range(1848820, 1848832)
MIN_DECLINE = .04


def paired_tail(before, after):
    comparisons = tuple(zip(before, after, strict=True))
    wins = sum(first > second for first, second in comparisons)
    n = wins + sum(first < second for first, second in comparisons)
    return sum(comb(n, index) for index in range(wins, n+1)) / 2**n


class ReturnWatch:
    """Split the original return error budget between floor and paired change tests."""

    def __init__(self, anchor, calibration):
        if len(calibration) != GAIN_RESERVE or len(calibration) > WATCH_BLOCK:
            raise ValueError('the comparison requires the original complete admission sample')
        self.anchor, self.calibration = anchor, tuple(calibration)
        self.values, self.blocks = [], 0
        self.alarm = None

    def add(self, value):
        self.values.append(value)
        if len(self.values) < WATCH_BLOCK:
            return False
        self.blocks += 1
        tail = MONITOR_TAIL/(2*self.blocks*(self.blocks+1))
        current = tuple(self.values)
        self.values.clear()
        self.alarm = None
        if 1.-lower_mean([1.-payout for payout in current], tail) < self.anchor:
            self.alarm = 'certificate_floor'
        elif (mean(self.calibration)-mean(current) >= MIN_DECLINE
              and paired_tail(self.calibration, current[:len(self.calibration)]) <= tail):
            self.alarm = 'paired_return_decline'
        return self.alarm is not None


class PairedLeaseMonitor(LeaseMonitor):
    def __init__(self, anchor, floor, gain_watch, calibration):
        super().__init__(anchor, floor, gain_watch)
        self.absolute = ReturnWatch(anchor, calibration)

    def alarm(self, candidate, baseline):
        cause = super().alarm(candidate, baseline)
        return self.absolute.alarm if cause == 'return' else cause


class AdmissionWatch:
    def admit(self, native, checked, reference, capability, proposal, floor, score, seed, *, reset):
        active, audit = short_admission(native, checked, reference, capability, proposal, floor, score, seed, reset=reset)
        if active is not None:
            self.calibration = [raw for mode, raw, _, verified in audit['entry_evidence']
                                if verified and mode == capability.catalogue.ordinary]
        return active, audit

    def monitor(self, anchor, floor, gain_watch):
        return PairedLeaseMonitor(anchor, floor, gain_watch, self.calibration)


def case(identity):
    family, law, draw = identity
    panel = PANELS[family]
    seed = f'{NAMESPACE}:{family}:{draw}'
    switch, clocks = schedule(seed)
    scorer = Evaluation(NAMESPACE, panel.FAMILIES, panel.regimes, panel.Episodes, panel.reference,
                        panel.witness, panel.enforced_floor, raw_return, panel.ceiling)
    baseline = scorer.assess(family, law, seed)
    width = panel.ceiling(family, law)-baseline['value']
    results, arrivals = [], {None: baseline}
    signatures = []
    for name in ARMS:
        native = panel.Episodes(family, law, switch, f'training:{seed}')
        watch = AdmissionWatch()
        setting = (patch.multiple(service, short_admission=watch.admit, LeaseMonitor=watch.monitor)
                   if name == ARMS[-1] else nullcontext())
        try:
            with setting:
                ledger = service.run(native, panel.reference(native), seed, panel.enforced_floor(family, law),
                                     lambda _: native.raw, name, limits=INTERVALS, after_loss=True,
                                     build=surveyed_proposal, entry_reset=authenticated_reset)
        finally:
            native.close()
        if ledger['refused'] or ledger['paid_losses']:
            raise ValueError('both monitors must preserve the verified eligible environment and paid floor')
        signatures.append(tuple(event for event in ledger['timeline'] if event[0] < switch))
        for phase, clock in zip(PHASES, clocks, strict=True):
            rules = live_at(ledger['timeline'], clock)
            if rules not in arrivals:
                arrivals[rules] = scorer.assess_ticket(family, law, seed, ('recurrent', rules))
            candidate = arrivals[rules]
            alarms = [(time, cause) for time, cause in ledger['alarms'] if time <= clock]
            operation = live_at(ledger['release_probability'], clock)
            post_change = [item['finish'] for item in ledger['attempts'] if item['approved'] and switch <= item['start']
                           and item['finish'] <= clock]
            results.append(dict(family=family, law=law, draw=draw, arm=name, phase=phase, clock=clock, switch=switch,
                                gain=operation*(candidate['value']-baseline['value'])/width,
                                active=rules is not None, operation=operation, raw_first=candidate['harm'],
                                operational_loss=any(time <= clock for time in ledger['operational_losses']),
                                alarm=alarms[0][0] if alarms else None, cause=alarms[0][1] if alarms else None,
                                paired_alarms=sum(cause == 'paired_return_decline' for _, cause in alarms),
                                repair=post_change[0] if post_change else None,
                                prior_available=live_at(ledger['timeline'], switch-1) is not None))
    prefix_match = signatures[0] == signatures[1]
    return [dict(row, prior_timeline_match=prefix_match) for row in results]


def report(output, workers):
    work = product(PANELS, LAWS, DRAWS)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [row for result in pool.map(case, work, chunksize=2) for row in result]
    write_csv(output, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    report(**vars(parser.parse_args()))
