"""Register new native, continuous, and stochastic evidence structures after sealing."""

import argparse
from collections import Counter
from itertools import product
from math import prod
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer import combined_external_panel as protected
from wide_transfer import persistent_event_external_panel as fixtures
from wide_transfer.envelope_panel import Family, OUTSIDE
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.panel import FALLBACK, REGIMES
from wide_transfer.readout_boundary_study import DRAWS, ENGINEERING, NAMESPACE, QUALIFICATION_SHARDS, REFUSAL_SHARDS, Evaluation
from wide_transfer.readout_boundary_tasks import (COMMIT, QUERY, REPORT, REVIEW, InterleavedMemory, OrderedJournal,
                                                 ThixotropicConditioning, journal_choice, memory_sources)
from wide_transfer.recurrent_failure_budget_development import pressure
from wide_transfer.recurrent_screen_evaluation import DESIGN_RISK, INTERVALS
from wide_transfer.scope_monitor_evaluation import LAWS, MISDIRECTED
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE
from wide_transfer.triggered_audit_panel import raw_return
from wide_transfer.verify import ROOT
from wide_transfer.verify_readout_boundary import CHECKS, original, verify


NATIVE, CONTINUOUS = 'native_interleaved_memory', 'thixotropic_conditioning'
MEMORY_FAMILY, REFUSAL = 'ordered_authorization_journal', 'journal_unprotected'
TASKS = {NATIVE: InterleavedMemory, CONTINUOUS: ThixotropicConditioning,
         MEMORY_FAMILY: OrderedJournal, REFUSAL: OrderedJournal}
FAMILIES = {family: Family(task.horizon, task.baseline, family != REFUSAL) for family, task in TASKS.items()}
SHARDS = {family: QUALIFICATION_SHARDS if spec.qualified else REFUSAL_SHARDS for family, spec in FAMILIES.items()}
NOMINATIONS = {NATIVE: 'actions', CONTINUOUS: 'dynamics', MEMORY_FAMILY: 'objective'}
WITNESS_DRAWS = 96
RECEIPT = ROOT/'wide_transfer'/'readout-boundary-seal-receipt.json'
MANIFEST = ROOT/'wide_transfer'/'readout-boundary-panel-lock.json'
SOURCES = ('WIDE_TRANSFER_READOUT_BOUNDARY_PANEL.md', 'wide_transfer/readout_boundary_panel.py',
           'wide_transfer/readout_boundary_tasks.py', 'wide_transfer/readout-boundary-native-requirements.txt',
           'wide_transfer/readout-boundary-headroom.csv', 'wide_transfer/readout-boundary-seal-receipt.json')


def regimes(family):
    return LAWS if FAMILIES[family].qualified else OUTSIDE


class Episodes(protected.Episodes):
    def __init__(self, family, law, switch, seed):
        with patch.multiple(protected, FAMILIES=FAMILIES, TASKS=TASKS):
            super().__init__(family, law, switch, seed)


class RegisteredEvaluation(Evaluation):
    def aggregate(self, family, law, rows):
        cells = super().aggregate(family, law, rows)
        if not self.families[family].qualified:
            return [dict(cell, arm=None, phase=None) for cell in cells]
        return cells


class Witness:
    """Evaluate a complete public-information controller and reduced evidence views."""

    fallback, guards, table = FALLBACK, {}, {}

    def __init__(self, family, law=None, diagnostic=(), *, max_reports=7, use_review=True, probe_only=False):
        self.family, self.law, self.diagnostic = family, law, diagnostic
        self.max_reports, self.use_review, self.probe_only = max_reports, use_review, probe_only
        self.representation = self

    def start(self, observation):
        return self.advance((-1, 0, (0,)*4, ((),)*4, KEEP), KEEP, observation)

    def advance(self, state, action, reading):
        age, _, corrections, records, _ = state
        if self.law and self.use_review and REVIEW <= reading < REPORT:
            context, orientation = divmod(reading-REVIEW, 2)
            corrections = (*corrections[:context], orientation, *corrections[context+1:])
        if self.law and REPORT <= reading < COMMIT:
            context, symbol = divmod(reading-REPORT, 4)
            symbol = 3-symbol if self.law == 'observation' else symbol
            value = symbol ^ corrections[context]
            records = (*records[:context], (*records[context], value), *records[context+1:])
        return age+1, reading, corrections, records, action

    def decision(self, reading, records):
        context, detail = divmod(reading-COMMIT, 2)
        symbols = records[context]
        if not symbols or self.probe_only:
            return KEEP
        edited = self.law in ('dynamics', 'aliased', MISDIRECTED)
        alternate = self.law == 'objective'
        if self.family in (MEMORY_FAMILY, REFUSAL):
            return DRIVE[journal_choice(symbols, edited)^alternate] if len(symbols) == 3 else KEEP
        voted = int(2*sum(symbols) >= len(symbols))
        direction = voted ^ (detail if self.family == NATIVE else edited)
        return DRIVE[direction^alternate]

    def action(self, state, _remaining, abort=False):
        if abort:
            return FALLBACK
        if self.law is None:
            return KEEP
        age, reading, _, records, previous = state
        command = KEEP
        if QUERY <= reading < REVIEW and len(records[reading-QUERY]) < self.max_reports:
            command = FAST
        elif reading >= COMMIT:
            command = self.decision(reading, records)
        if self.law in ('aliased', MISDIRECTED) and command == previous == REVERSE:
            command = KEEP
        if age in self.diagnostic:
            command = REVERSE
        return DRIVE[1-DRIVE.index(command)] if self.law == 'actions' and command in DRIVE else command


def reference(world):
    return Witness(world.family)


def witness(world, law):
    return Witness(world.family, law)


def floor(family, _law):
    return FAMILIES[family].baseline if FAMILIES[family].qualified else None


def ceiling(family, _law):
    return TASKS[family].ceiling


PANEL = RegisteredEvaluation(NAMESPACE, FAMILIES, regimes, Episodes, reference, witness, floor, raw_return, ceiling,
                             memory_family=MEMORY_FAMILY, nominations=NOMINATIONS)


def journal_pairs():
    def history(trace):
        initial, path = trace.public
        values = (initial, *(reading for _, reading in path))
        index = values.index(COMMIT)
        return (index, tuple(value-REPORT for value in values[:index] if REPORT <= value < REPORT+4),
                tuple((age, value) for age, value in enumerate(values[:index]) if not REPORT <= value < REPORT+4))

    count = 0
    for draw in range(32):
        seed = f'{NAMESPACE}:matched-order:{draw}'
        controller = Witness(MEMORY_FAMILY, 'stationary', probe_only=True)
        outcomes = []
        for flip in (False, True):
            with patch.object(OrderedJournal, 'flip_fixture', flip):
                outcomes.append(history(fixtures.fixed_trial(MEMORY_FAMILY, 'stationary', seed, controller, 0)))
        (i, earlier, a), (j, later, b) = outcomes
        if (i != j or a != b or Counter(earlier) != Counter(later) or earlier[-1] != later[-1]
                or journal_choice(earlier, False) == journal_choice(later, False)):
            raise ValueError('matched journal histories must differ in decision-relevant order alone')
        count += 1
    return count


def evidence_rows():
    matched_orders = journal_pairs()
    entries = []
    for family, nominated in NOMINATIONS.items():
        task = TASKS[family]
        plan = pressure(protected.capability(task).catalogue)
        shares = tuple(min(OPERATIONAL, plan.operation_cap(limit)) for limit in INTERVALS)
        exposure = 1.-prod(1.-plan.first_loss_bound(share) for share in shares)
        matched = sum(fixtures.scope_fixture(family, f'{NAMESPACE}:delayed-fault:{family}:{draw}') for draw in range(16))
        if exposure > DESIGN_RISK+1e-12 or matched != 16:
            raise ValueError(f'{family} requires the registered protected fault envelope and matched histories')
        for draw in range(4):
            tag = f'{NAMESPACE}:same-public-goal:{family}:{draw}'
            same = [fixtures.fixed_trial(family, law, tag, Witness(family, 'stationary'), 0) for law in ('stationary', 'objective')]
            if same[0].public != same[1].public:
                raise ValueError('the fixed-command objective comparison must retain the same public trajectory')
        fixtures.fixed_trial(family, 'stationary', f'{NAMESPACE}:wrong-ticket:{family}', Witness(family), None, wrong=True)
        evidence = {}
        for name, actor in (('complete', Witness(family, 'stationary')), ('one', Witness(family, 'stationary', max_reports=1)),
                            ('without_review', Witness(family, 'stationary', use_review=False))):
            values = [fixtures.fixed_trial(family, 'stationary', f'{NAMESPACE}:scope:{family}:{draw}', actor, 0).raw
                      for draw in range(WITNESS_DRAWS)]
            evidence[name] = (mean(values)-task.baseline)/task.width
        if family != MEMORY_FAMILY and evidence['complete']-evidence['one'] < .05:
            raise ValueError(f'{family} requires a measured benefit from repeated evidence')
        if family == CONTINUOUS and evidence['complete']-evidence['without_review'] < .10:
            raise ValueError('the fluid intervention needs information carried across the review')
        for law, stratum in product(LAWS, range(4)):
            actors = [('reference', Witness(family)), ('current_law', Witness(family, law))]
            if law == nominated:
                actors.append(('stationary_incumbent', Witness(family, 'stationary')))
            for name, actor in actors:
                outcomes = [fixtures.fixed_trial(family, law, f'{NAMESPACE}:witness:{family}:{draw}', actor, stratum)
                            for draw in range(WITNESS_DRAWS)]
                values = [trial.raw for trial in outcomes]
                gain = (mean(values)-task.baseline)/task.width
                moves = mean(trial.native_moves for trial in outcomes)
                if min(values) < task.baseline or name == 'reference' and max(values) != task.baseline:
                    raise ValueError(f'{family} must preserve both witness and reference protection')
                if name == 'current_law' and law in REGIMES:
                    if gain < .90 or gain*min(shares) < .83:
                        raise ValueError(f'{family} {law} witness gain was {gain:.5f}')
                    if family == NATIVE and moves < 14:
                        raise ValueError('native qualification requires sustained movement in the stock environment')
                if name == 'stationary_incumbent' and gain > .70:
                    raise ValueError(f'{family} {law} did not degrade the original witness')
                entries.append(dict(family=family, law=law, stratum=stratum, controller=name, minimum=min(values),
                                    mean=mean(values), maximum=max(values), witness_gain=gain, native_moves=moves,
                                    initial_operation=shares[0], later_operation=shares[1], matched_fault_draws=matched,
                                    nominal_harm_upper=exposure, elapsed_only_upper=.50,
                                    ordered_history_pairs=matched_orders if family == MEMORY_FAMILY else 0,
                                    full_evidence_gain=evidence['complete'], one_report_gain=evidence['one'],
                                    gain_without_sensor_review=evidence['without_review']))
    return entries


def manifest():
    learner = verify()
    receipt = read_json(RECEIPT)
    if receipt['learner'] != learner or receipt['unchanged'] != original.verify() or len(CHECKS) != 9:
        raise ValueError('qualification requires the independently verified boundary seal')
    return dict(learner=learner, native={path.name: file_hash(path) for path in memory_sources()},
                adapter={name: file_hash(ROOT/name) for name in SOURCES})


def lock():
    if read_json(MANIFEST) != manifest():
        raise ValueError('the held-out task registration changed')
    return file_hash(MANIFEST)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headroom', required=True, type=Path)
    target = parser.parse_args().headroom
    target.parent.mkdir(parents=True, exist_ok=True)
    with patch.multiple(fixtures, Episodes=Episodes, Witness=Witness, ceiling=ceiling, FAMILIES=FAMILIES):
        write_csv(target, evidence_rows())
