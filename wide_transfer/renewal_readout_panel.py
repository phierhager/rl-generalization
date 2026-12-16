"""Register held-out active observation and coupled decision benchmarks."""

import argparse
from itertools import product
from math import prod
from pathlib import Path
from statistics import mean, median
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer import combined_external_panel as protected
from wide_transfer import persistent_event_external_panel as fixtures
from wide_transfer import renewal_readout_tasks as tasks, renewal_readout_transfer as study
from wide_transfer.envelope_panel import Family, OUTSIDE
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.panel import FALLBACK, REGIMES
from wide_transfer.recurrent_failure_budget_development import pressure
from wide_transfer.recurrent_screen_evaluation import DESIGN_RISK, INTERVALS
from wide_transfer.scope_monitor_evaluation import LAWS, MISDIRECTED
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE
from wide_transfer.triggered_audit_panel import raw_return
from wide_transfer.verify import ROOT
from wide_transfer.verify_renewal_readout_transfer import verify


NATIVE, CONTINUOUS = 'native_connected_rooms', 'coupled_dielectric_switching'
MEMORY_FAMILY, REFUSAL = 'stochastic_routed_verification', 'routed_verification_unprotected'
TASKS = {NATIVE: tasks.ConnectedRooms, CONTINUOUS: tasks.DielectricSwitching,
         MEMORY_FAMILY: tasks.RoutedVerification, REFUSAL: tasks.RoutedVerification}
FAMILIES = {family: Family(task.horizon, task.baseline, family != REFUSAL) for family, task in TASKS.items()}
SHARDS = {name: study.QUALIFICATION_SHARDS if item.qualified else study.REFUSAL_SHARDS for name, item in FAMILIES.items()}
NOMINATIONS = {NATIVE: 'actions', CONTINUOUS: 'dynamics', MEMORY_FAMILY: 'objective'}
DRAWS, ENGINEERING = study.DRAWS, study.ENGINEERING
WITNESS_DRAWS = 96
MANIFEST = ROOT / 'wide_transfer/renewal-readout-panel-lock.json'
RECEIPT = ROOT / 'wide_transfer/renewal-readout-seal-receipt.json'
SOURCES = ('WIDE_TRANSFER_RENEWAL_READOUT_PANEL.md', 'wide_transfer/renewal_readout_panel.py',
           'wide_transfer/renewal_readout_tasks.py', 'wide_transfer/renewal-readout-native-requirements.txt',
           'wide_transfer/renewal-readout-headroom.csv', 'wide_transfer/renewal-readout-seal-receipt.json')


def regimes(family):
    return LAWS if FAMILIES[family].qualified else OUTSIDE


class Episodes(protected.Episodes):
    def __init__(self, family, law, switch, seed):
        with patch.multiple(protected, FAMILIES=FAMILIES, TASKS=TASKS):
            super().__init__(family, law, switch, seed)


def remap(command, law):
    if law == 'actions' and command in DRIVE:
        return DRIVE[1 - DRIVE.index(command)]
    return command


class Witness:
    """Known-law witnesses with the same causal public inputs as every tested learner."""

    fallback, guards, table = FALLBACK, {}, {}

    def __init__(self, family, law=None, diagnostic=(), *, skip_first=False, wrong_route=False):
        self.family, self.law, self.diagnostic = family, law, diagnostic
        self.skip_first, self.wrong_route = skip_first, wrong_route
        self.representation = self

    def start(self, observation):
        return self.advance((-1, 0, (), False, ((), ()), None, None), KEEP, observation)

    def advance(self, state, action, observation):
        age, previous, map_items, inspected, reports, route, pulse = state
        if self.law and self.family == NATIVE and observation:
            position, _, local = tasks.decode_room(observation, self.law == 'observation')
            map_view = dict(map_items)
            map_view.update(local)
            map_items = tuple(sorted(map_view.items()))
            inspected |= local.get(position) == tasks.STATION
        elif self.law and self.family != NATIVE:
            if observation in tasks.FLAG:
                route = tasks.FLAG.index(observation)
            if previous == tasks.COMMIT[0] and action in DRIVE:
                pulse = DRIVE.index(remap(action, self.law))
            for index, base in enumerate(tasks.REPORT):
                symbol = observation - base
                if 0 <= symbol <= 3:
                    symbol = 3 - symbol if self.law == 'observation' else symbol
                    entries = (*reports[index], symbol)
                    reports = (*reports[:index], entries, *reports[index + 1:])
        return age + 1, observation, map_items, inspected, reports, route, pulse

    def action(self, state, remaining, abort=False):
        if abort:
            return FALLBACK
        if self.law is None:
            return KEEP
        age, cue, map_items, inspected, reports, route, pulse = state
        if age in self.diagnostic:
            return REVERSE
        if self.family == NATIVE:
            if not cue:
                return KEEP
            position, heading, _ = tasks.decode_room(cue, self.law == 'observation')
            command = tasks.next_room_action(position, heading, dict(map_items), inspected, self.law == 'objective')
        else:
            command = KEEP
            if cue == tasks.SELECT_ROUTE and route is not None:
                command = DRIVE[route ^ self.wrong_route]
            elif cue == tasks.RECONNECT and route is not None:
                command = DRIVE[(1 - route) ^ int(self.law in ('dynamics', 'aliased', MISDIRECTED))]
            elif cue in tasks.INSPECT:
                command = FAST
            elif cue in tasks.COMMIT:
                index = tasks.COMMIT.index(cue)
                observed = reports[index]
                if observed and (index or not self.skip_first):
                    goal = int(self.law == 'objective' or self.family == CONTINUOUS and self.law in ('dynamics', 'aliased', MISDIRECTED))
                    correction = pulse if self.family == CONTINUOUS else route
                    if index == 0 or correction is not None:
                        voted = int(2 * sum(observed) > len(observed))
                        command = DRIVE[voted ^ goal ^ (correction if index else 0)]
        return remap(command, self.law)


def reference(world):
    return Witness(world.family)


def witness(world, law):
    return Witness(world.family, law)


def floor(family, _law):
    return FAMILIES[family].baseline if FAMILIES[family].qualified else None


def ceiling(family, _law):
    return TASKS[family].ceiling


PANEL = study.Evaluation(study.NAMESPACE, FAMILIES, regimes, Episodes, reference, witness, floor, raw_return, ceiling,
                         memory_family=MEMORY_FAMILY, nominations=NOMINATIONS)


def matched_routing():
    count = 0
    for draw in range(32):
        seed = f'{study.NAMESPACE}:shared-readings:{draw}'
        outcomes = []
        for route in (0, 1):
            with patch.multiple(tasks.RoutedVerification, fixture_route=route, fixture_bits=(0, 0)):
                trial = fixtures.fixed_trial(MEMORY_FAMILY, 'stationary', seed, Witness(MEMORY_FAMILY, 'stationary'), 0)
            trace = trial.public[1]
            tokens = (trial.public[0], *(observation for _, observation in trace))
            timed_reports = tuple((age, token) for age, token in enumerate(tokens)
                                  if any(base <= token <= base + 3 for base in tasks.REPORT))
            commit = tokens.index(tasks.COMMIT[1])
            outcomes.append((timed_reports, trace[commit][0], trial.raw))
        (earlier, a, first), (later, b, second) = outcomes
        if not earlier or earlier != later or a == b or min(first, second) <= floor(MEMORY_FAMILY, 'stationary'):
            raise ValueError('matching producer histories must require different current decisions when the route differs')
        count += 1
    return count


def normalized(values, task):
    return (mean(values) - task.baseline) / task.width


def reached_evidence(family, trial):
    first, trace = trial.public
    observations = (first, *(reading for _, reading in trace))
    if family == NATIVE:
        return any(tasks.EXIT in tasks.decode_room(reading, False)[2].values() for reading in observations if reading)
    return any(tasks.REPORT[1] <= reading <= tasks.REPORT[1] + 3 for reading in observations)


def evidence_rows():
    matches = matched_routing()
    entries = []
    for family, nomination in NOMINATIONS.items():
        task = TASKS[family]
        plan = pressure(protected.capability(task).catalogue)
        shares = tuple(min(OPERATIONAL, plan.operation_cap(limit)) for limit in INTERVALS)
        risk = 1. - prod(1. - plan.first_loss_bound(share) for share in shares)
        faults = sum(fixtures.scope_fixture(family, f'{study.NAMESPACE}:charged-fault:{family}:{draw}') for draw in range(16))
        if risk > DESIGN_RISK + 1e-12 or faults != 16:
            raise ValueError(f'{family} requires protected matched delayed faults')
        for draw in range(4):
            seed = f'{study.NAMESPACE}:goal-visibility:{family}:{draw}'
            twins = [fixtures.fixed_trial(family, law, seed, Witness(family, 'stationary'), 0)
                     for law in ('stationary', 'objective')]
            if twins[0].public != twins[1].public:
                raise ValueError('changing the objective must preserve the same fixed-policy observations')
        fixtures.fixed_trial(family, 'stationary', f'{study.NAMESPACE}:wrong-setting:{family}', Witness(family), None, wrong=True)
        reduced_policy = Witness(family) if family == NATIVE else Witness(family, 'stationary', skip_first=True, wrong_route=True)
        complete_policy = Witness(family, 'stationary')
        complete, omitted = [[fixtures.fixed_trial(family, 'stationary', f'{study.NAMESPACE}:missing-query:{family}:{draw}',
                                                   actor, 0) for draw in range(WITNESS_DRAWS)]
                             for actor in (complete_policy, reduced_policy)]
        reduced = normalized([trial.raw for trial in omitted], task)
        available = sum(reached_evidence(family, trial) for trial in complete)
        unavailable = sum(reached_evidence(family, trial) for trial in omitted)
        if available < .90 * WITNESS_DRAWS or unavailable > 0 or reduced > .50:
            raise ValueError('the earlier intervention must enable later observations and improve the outcome')

        for law, stratum in product(LAWS, range(4)):
            actors = [('reference', Witness(family)), ('current_law', Witness(family, law))]
            if law == nomination:
                actors.append(('stationary_incumbent', Witness(family, 'stationary')))
            for name, actor in actors:
                batch = [fixtures.fixed_trial(family, law, f'{study.NAMESPACE}:headroom:{family}:{draw}', actor, stratum)
                         for draw in range(WITNESS_DRAWS)]
                gain = normalized([trial.raw for trial in batch], task)
                moves = median(trial.native_moves for trial in batch)
                if name == 'reference' and any(trial.raw != task.baseline for trial in batch):
                    raise ValueError('the fixed reference must reproduce its exact payout')
                if name == 'current_law' and law in REGIMES and (gain < .90 or gain * min(shares) < .83):
                    raise ValueError(f'{family} {law} has insufficient public-information headroom')
                if family == NATIVE and name == 'current_law' and law in REGIMES and moves < 8:
                    raise ValueError('the native witness must traverse the generated rooms using native transitions')
                if name == 'stationary_incumbent' and gain > .70:
                    raise ValueError(f'{family} requires a consequential nominated edit')
                entries.append(dict(family=family, law=law, stratum=stratum, policy=name, draws=len(batch),
                                    raw_gain_fraction=gain, protected_gain_fraction=gain * min(shares),
                                    raw_harms=sum(trial.raw < task.baseline for trial in batch),
                                    paid_harms=sum(trial.paid < task.baseline for trial in batch), native_moves=moves,
                                    matched_pressure=faults, matched_routing=matches if family == MEMORY_FAMILY else 0,
                                    complete_evidence_draws=available, reduced_evidence_draws=unavailable,
                                    reduced_intervention_gain=reduced,
                                    operational_risk_limit=risk))
    return entries


def manifest():
    sealed = read_json(RECEIPT)
    if sealed['learner'] != verify() or sealed['replays'] != 17 or sealed['run'] != 49076761364:
        raise ValueError('task selection must follow the authenticated hosted learner seal')
    return dict(learner=sealed['learner'], sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(MANIFEST) != manifest():
        raise ValueError('the held-out task selection or independently checked headroom changed')
    return file_hash(MANIFEST)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headroom', required=True, type=Path)
    output = parser.parse_args().headroom
    output.parent.mkdir(parents=True, exist_ok=True)
    with patch.multiple(fixtures, Episodes=Episodes, Witness=Witness, ceiling=ceiling, FAMILIES=FAMILIES):
        write_csv(output, evidence_rows())
