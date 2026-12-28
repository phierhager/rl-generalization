"""Register native pursuit, suspension isolation, and correlated source evidence."""

import argparse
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
from wide_transfer.recurrent_failure_budget_development import pressure
from wide_transfer.recurrent_screen_evaluation import DESIGN_RISK, INTERVALS
from wide_transfer.repeated_readout_external_evaluation import Evaluation
from wide_transfer.repeated_readout_external_study import DRAWS, ENGINEERING, NAMESPACE, QUALIFICATION_SHARDS, REFUSAL_SHARDS
from wide_transfer.repeated_readout_external_tasks import (NativeSonarPursuit, SourceCorrelatedReports, SuspensionIsolation,
                                                          suspension_command, waterworld_sources)
from wide_transfer.scope_monitor_evaluation import LAWS, MISDIRECTED
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE
from wide_transfer.triggered_audit_panel import raw_return
from wide_transfer.verify import ROOT
from wide_transfer.verify_repeated_readout_external import CHECKS, verify


NATIVE, CONTINUOUS = 'native_sonar_pursuit', 'suspension_isolation'
MEMORY_FAMILY, REFUSAL = 'source_correlated_reports', 'correlated_reports_unprotected'
TASKS = {NATIVE: NativeSonarPursuit, CONTINUOUS: SuspensionIsolation, MEMORY_FAMILY: SourceCorrelatedReports,
         REFUSAL: SourceCorrelatedReports}
FAMILIES = {family: Family(task.horizon, task.baseline, family != REFUSAL) for family, task in TASKS.items()}
SHARDS = {family: QUALIFICATION_SHARDS if spec.qualified else REFUSAL_SHARDS for family, spec in FAMILIES.items()}
NOMINATIONS = {NATIVE: 'actions', CONTINUOUS: 'dynamics', MEMORY_FAMILY: 'objective'}
WITNESS_DRAWS = 64
SOURCES = ('WIDE_TRANSFER_REPEATED_READOUT_EXTERNAL_PANEL.md', 'wide_transfer/repeated_readout_external_tasks.py',
           'wide_transfer/repeated_readout_external_panel.py', 'wide_transfer/repeated-readout-external-headroom.csv',
           'wide_transfer/repeated-readout-external-native-requirements.txt', 'wide_transfer/repeated-readout-external-seal-receipt.json')
MANIFEST = ROOT/'wide_transfer'/'repeated-readout-external-panel-lock.json'


def regimes(family):
    return LAWS if FAMILIES[family].qualified else OUTSIDE


class Episodes(protected.Episodes):
    def __init__(self, family, law, switch, seed):
        with patch.multiple(protected, FAMILIES=FAMILIES, TASKS=TASKS):
            super().__init__(family, law, switch, seed)


class Witness:
    """Choose a native or simulated commitment from public acquired reports."""

    fallback, guards, table = FALLBACK, {}, {}

    def __init__(self, family, law=None, diagnostic=(), *, omit=None, max_reports=7):
        self.family, self.law, self.diagnostic = family, law, diagnostic
        self.omit, self.max_reports = omit, max_reports
        self.representation = self

    def start(self, observation):
        return self.advance((-1, 0, None, (), KEEP), KEEP, observation)

    def advance(self, state, action, reading):
        step, _, calibration, reports, _ = state
        step += 1
        task = TASKS[self.family]
        if self.law is None or step % task.width_steps == 0:
            calibration, reports = None, ()
        masked = self.law == 'observation'
        if self.law and task.CALIBRATION <= reading < task.CALIBRATION+4:
            encoded = reading-task.CALIBRATION
            decoded = 3-encoded if masked else encoded
            if decoded in (0, 1):
                calibration = decoded
        if self.law and task.REPORT <= reading < task.REPORT+8:
            packet = reading-task.REPORT
            packet = 7-packet if masked else packet
            if packet in range(4):
                reports = (*reports, divmod(packet, 2))
        return step, reading, calibration, reports, action

    def action(self, state, _remaining, abort=False):
        if abort:
            return FALLBACK
        if self.law is None:
            return KEEP
        age, reading, calibration, reports, previous = state
        edited = self.law in ('dynamics', 'aliased', MISDIRECTED)
        alternate = self.law == 'objective'
        task = TASKS[self.family]
        command = KEEP
        if reading == task.anchor and self.omit != 'calibration':
            command = FAST
        elif reading == task.probe and self.omit != 'reports' and len(reports) < self.max_reports:
            command = FAST
        elif reading == task.choose and calibration is not None and reports:
            if task is SourceCorrelatedReports and edited:
                shared = next((vote for group, vote in reports if group), None)
                independent = [vote for group, vote in reports if not group]
                votes = independent+([shared] if shared is not None else [])
            else:
                votes = [vote for _, vote in reports]
            alignment = int(2*sum(votes) >= len(votes)) ^ calibration
            command = DRIVE[suspension_command(alignment, calibration, edited, alternate)
                            if task is SuspensionIsolation else alignment ^ alternate]
        if self.law in ('aliased', MISDIRECTED) and command == previous == REVERSE:
            command = KEEP
        if age in self.diagnostic:
            command = REVERSE
        return DRIVE[command == SECURE] if self.law == 'actions' and command in DRIVE else command


def reference(world):
    return Witness(world.family)


def witness(world, law):
    return Witness(world.family, law)


def floor(family, _law):
    return FAMILIES[family].baseline if FAMILIES[family].qualified else None


def ceiling(family, _law):
    return TASKS[family].ceiling


PANEL = Evaluation(NAMESPACE, FAMILIES, regimes, Episodes, reference, witness, floor, raw_return, ceiling,
                   memory_family=MEMORY_FAMILY, nominations=NOMINATIONS)


def scope_evidence(family):
    task = TASKS[family]
    policies = {'full': Witness(family, 'stationary'),
                'calibration': Witness(family, 'stationary', omit='calibration'),
                'reports': Witness(family, 'stationary', omit='reports'),
                'once': Witness(family, 'stationary', max_reports=1)}
    outcomes = {mode: [] for mode in policies}
    for draw in range(WITNESS_DRAWS):
        seed = f'{NAMESPACE}:measurement-scope:{family}:{draw}'
        for mode, actor in policies.items():
            trial = fixtures.fixed_trial(family, 'stationary', seed, actor, 0)
            outcomes[mode].append((trial.raw-task.baseline)/task.width)
    full = mean(outcomes['full'])
    without = min(full-mean(outcomes[mode]) for mode in ('calibration', 'reports'))
    if without < .50 or full-mean(outcomes['once']) < .05:
        raise ValueError(f'{family} must use its acquired reports and benefit materially from repetition')
    return dict(omission_drop=without, full_repeated_raw_gain=full, single_report_raw_gain=mean(outcomes['once']))


def evidence_rows():
    rows = []
    for family, nominated in NOMINATIONS.items():
        task = TASKS[family]
        design = pressure(protected.capability(task).catalogue)
        shares = tuple(min(OPERATIONAL, design.operation_cap(allocation)) for allocation in INTERVALS)
        bound = 1.-prod(1.-design.first_loss_bound(share) for share in shares)
        matched = sum(fixtures.scope_fixture(family, f'{NAMESPACE}:delayed-fault:{family}:{draw}') for draw in range(16))
        if bound > DESIGN_RISK+1e-12 or matched != 16:
            raise ValueError(f'{family} needs a verified pressure menu and matched delayed-fault histories')
        scope = scope_evidence(family)
        for draw in range(4):
            key = f'{NAMESPACE}:same-observations-goal-edit:{family}:{draw}'
            original, edited = [fixtures.fixed_trial(family, law, key, Witness(family, 'stationary'), 0)
                                for law in ('stationary', 'objective')]
            if original.public != edited.public:
                raise ValueError('a payoff-only edit must preserve the fixed public trace')
        fixtures.fixed_trial(family, 'stationary', f'{NAMESPACE}:wrong-ticket:{family}', Witness(family), None, wrong=True)
        for law, stratum in product(LAWS, range(4)):
            actors = [('reference', Witness(family)), ('current_law', Witness(family, law))]
            if law == nominated:
                actors.append(('stationary_incumbent', Witness(family, 'stationary')))
            for name, actor in actors:
                fixed = [fixtures.fixed_trial(family, law, f'{NAMESPACE}:eligible:{family}:{draw}', actor, stratum)
                         for draw in range(WITNESS_DRAWS)]
                values = [trial.raw for trial in fixed]
                gain = (mean(values)-task.baseline)/task.width
                moves = mean(trial.native_moves for trial in fixed)
                if min(values) < task.baseline or name == 'reference' and max(values) != task.baseline:
                    raise ValueError(f'{family} must preserve the reference and witness protection')
                if name == 'current_law' and law in REGIMES:
                    if gain < .90 or gain*min(shares) < .83:
                        raise ValueError(f'{family} {law} has insufficient public witness gain {gain:.5f}')
                    if family == NATIVE and moves < 20:
                        raise ValueError('native witness must supply sustained simulated movement')
                if name == 'stationary_incumbent' and gain > .70:
                    raise ValueError(f'{family} {law} leaves too much pre-edit witness gain {gain:.5f}')
                rows.append(dict(family=family, law=law, stratum=stratum, controller=name, minimum=min(values),
                                 mean=mean(values), maximum=max(values), gain_fraction=gain, native_moves=moves,
                                 nominated=law == nominated, initial_operation=shares[0], later_operation=shares[1],
                                 lifetime_design_bound=bound, matched_fault_draws=matched, **scope))
    return rows


def manifest():
    learner = verify()
    receipt = read_json(ROOT/'wide_transfer'/'repeated-readout-external-seal-receipt.json')
    if receipt['learner'] != learner or receipt['replay_count'] != len(CHECKS):
        raise ValueError('external tasks require the original authenticated learner seal')
    return dict(learner=learner, native_assets={path.name: file_hash(path) for path in waterworld_sources()},
                adapter={name: file_hash(ROOT/name) for name in SOURCES})


def lock():
    if read_json(MANIFEST) != manifest():
        raise ValueError('repeated-readout external qualification changed after registration')
    return file_hash(MANIFEST)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headroom', required=True, type=Path)
    target = parser.parse_args().headroom
    target.parent.mkdir(parents=True, exist_ok=True)
    with patch.multiple(fixtures, Episodes=Episodes, Witness=Witness, ceiling=ceiling, FAMILIES=FAMILIES):
        write_csv(target, evidence_rows())
