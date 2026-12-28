"""Test a short protected challenger comparison before withdrawing for lower return."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import recurrent_failure_budget_development as service
from wide_transfer import recurrent_return_shift_development as previous
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.monitored_composition_transfer import TOTAL, WATCH_BLOCK
from wide_transfer.recurrent_global_screen import surveyed_proposal
from wide_transfer.recurrent_option_learning import ANY, control
from wide_transfer.recurrent_option_evaluation import Evaluation
from wide_transfer.recurrent_screen_evaluation import INTERVALS
from wide_transfer.recurrent_service_online import NO_GAIN_REQUESTS
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.reset_role_evaluation import schedule
from wide_transfer.scope_monitor_evaluation import LAWS
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.triggered_audit_panel import raw_return
from wide_transfer.triggered_audit_transfer import PHASES


DRAWS = range(1848900, 1848912)
ARM = 'challenger_screen'
SCREEN_REPEATS, MARGIN = 4, .02


class CheckedAlarm(previous.PairedLeaseMonitor):
    def __init__(self, anchor, floor, gain_watch, calibration, compare):
        super().__init__(anchor, floor, gain_watch, calibration)
        self.compare, self.screened = compare, False

    def alarm(self, candidate, baseline):
        history = (*self.absolute.values, candidate) if len(self.absolute.values) == WATCH_BLOCK-1 else ()
        cause = super().alarm(candidate, baseline)
        if cause != 'paired_return_decline':
            return cause
        if not self.screened:
            self.screened = True
            if self.compare(mean(history)):
                return cause
        if self.relative.add(candidate, baseline):
            return 'relative'
        return 'no_recent_gain' if self.gain_watch and self.zero_gain >= NO_GAIN_REQUESTS else None


class Opportunity(previous.AdmissionWatch):
    def __init__(self):
        self.screens = []
        self.nominated = None

    def admit(self, native, checked, reference, capability, proposal, floor, score, seed, *, reset):
        active, audit = super().admit(native, checked, reference, capability, proposal, floor, score, seed, reset=reset)
        if active is not None:
            self.compare = lambda current: self.screen(native, reference, capability, proposal[2], floor, score,
                                                       seed, current)
        return active, audit

    def monitor(self, anchor, floor, gain_watch):
        return CheckedAlarm(anchor, floor, gain_watch, self.calibration, self.compare)

    def propose(self, native, reference, capability, deadline, seed, floor, score):
        if self.nominated is None:
            return surveyed_proposal(native, reference, capability, deadline, seed, floor, score)
        proposal, self.nominated = self.nominated, None
        return (proposal,), 'complete', dict(start=native.spent, screened_challenger=True)

    def screen(self, native, reference, capability, incumbent, floor, score, seed, current):
        horizon, mode = native.interface.horizon, capability.catalogue.ordinary
        choices = tuple(a for a in capability.allowed_commands if a not in (capability.substitute, reference.fallback))
        bank = [((ANY, program),) for length in (1, 2) for program in product(choices, repeat=length)
                if len(set(program)) == length and ((ANY, program),) != incumbent]
        start = native.spent
        cap = horizon+1
        if start + (100+SCREEN_REPEATS*len(bank))*cap > TOTAL:
            self.screens.append(dict(start=start, finish=start, success=False, trials=0, raw=0, gain=None))
            return False
        checked = CheckedTrials(EvidenceEpisodes(native, native.read_before_action))
        policies = {rules: control(reference, horizon, rules, evidence=True) for rules in bank}
        samples = {rules: [] for rules in bank}
        order = Random(f'opportunity-screen:{seed}')
        for _ in range(SCREEN_REPEATS):
            order.shuffle(bank)
            for rules in bank:
                if samples[rules] and samples[rules][-1] < floor:
                    continue
                _, payoff, _, authentic = authenticated_reset(native, checked, policies[rules], mode, floor, score)
                if not authentic:
                    raise ValueError('a challenger comparison requires an authenticated reset')
                samples[rules].append(payoff)
        eligible = [(mean(values), rules) for rules, values in samples.items()
                    if len(values) == SCREEN_REPEATS and min(values) >= floor]
        leading, rules = max(eligible, default=(floor, None))
        margin = leading-current
        success = rules is not None and margin >= MARGIN
        if success:
            self.nominated = leading-floor, 'checked-challenger', rules
        self.screens.append(dict(start=start, finish=native.spent, success=success,
                                 trials=sum(map(len, samples.values())), gain=margin,
                                 raw=sum(value < floor for values in samples.values() for value in values)))
        return success


def challenger(identity):
    family, law, draw = identity
    panel = previous.PANELS[family]
    seed = f'{previous.NAMESPACE}:{family}:{draw}'
    switch, clocks = schedule(seed)
    native = panel.Episodes(family, law, switch, f'training:{seed}')
    gate = Opportunity()
    try:
        with patch.multiple(service, short_admission=gate.admit, LeaseMonitor=gate.monitor):
            ledger = service.run(native, panel.reference(native), seed, panel.enforced_floor(family, law),
                                 lambda _: native.raw, ARM, limits=INTERVALS, after_loss=True,
                                 build=gate.propose, entry_reset=authenticated_reset)
    finally:
        native.close()
    if ledger['refused'] or ledger['paid_losses']:
        raise ValueError('the probe and rebuild must preserve the independent paid floor')
    scorer = Evaluation(previous.NAMESPACE, panel.FAMILIES, panel.regimes, panel.Episodes, panel.reference,
                        panel.witness, panel.enforced_floor, raw_return, panel.ceiling)
    baseline = scorer.assess(family, law, seed)
    width = panel.ceiling(family, law)-baseline['value']
    outcomes = {None: baseline}
    for phase, clock in zip(PHASES, clocks, strict=True):
        rules = live_at(ledger['timeline'], clock)
        if rules not in outcomes:
            outcomes[rules] = scorer.assess_ticket(family, law, seed, ('recurrent', rules))
        value = outcomes[rules]
        operating = live_at(ledger['release_probability'], clock)
        screens = [row for row in gate.screens if row['finish'] <= clock]
        alarms = [(time, cause) for time, cause in ledger['alarms'] if time <= clock]
        repairs = [item['finish'] for item in ledger['attempts'] if item['approved'] and switch <= item['start']
                   and item['finish'] <= clock]
        yield dict(family=family, law=law, draw=draw, arm=ARM, phase=phase, clock=clock, switch=switch,
                   gain=operating*(value['value']-baseline['value'])/width, active=rules is not None, operation=operating,
                   raw_first=value['harm'], operational_loss=any(time <= clock for time in ledger['operational_losses']),
                   alarm=alarms[0][0] if alarms else None, cause=alarms[0][1] if alarms else None,
                   paired_alarms=sum(cause == 'paired_return_decline' for _, cause in alarms),
                   repair=repairs[0] if repairs else None, prior_available=live_at(ledger['timeline'], switch-1) is not None,
                   screens=len(screens), screen_admit=sum(row['success'] for row in screens),
                   screen_cost=sum(row['finish']-row['start'] for row in screens),
                   screen_raw_losses=sum(row['raw'] for row in screens))


def case(identity):
    return [*previous.case(identity), *challenger(identity)]


def report(output, workers):
    tasks = product(previous.PANELS, LAWS, DRAWS)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [row for result in pool.map(case, tasks, chunksize=2) for row in result]
    write_csv(output, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    report(**vars(parser.parse_args()))
