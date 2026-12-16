"""Register new readout and repair tasks after authenticating the hosted seal."""

import argparse
from itertools import product
from math import comb, prod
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
from wide_transfer.readout_recovery_external_evaluation import Evaluation
from wide_transfer.readout_recovery_external_study import DRAWS, ENGINEERING, NAMESPACE, QUALIFICATION_SHARDS, REFUSAL_SHARDS
from wide_transfer.readout_recovery_external_tasks import (LayeredWindDeposition, NativeHumanoidTransfer, NoisySampleIntegration,
                                                          WINDS, humanoid_asset, release_command)
from wide_transfer.recurrent_failure_budget_development import pressure
from wide_transfer.recurrent_screen_evaluation import DESIGN_RISK, INTERVALS
from wide_transfer.scope_monitor_evaluation import LAWS, MISDIRECTED
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE
from wide_transfer.triggered_audit_panel import raw_return
from wide_transfer.verify import ROOT
from wide_transfer.verify_readout_recovery_external import CHECKS, verify


NATIVE, CONTINUOUS, MEMORY_FAMILY, REFUSAL = 'native_humanoid_transfer', 'layered_wind_deposition', 'noisy_sample_integration', 'noisy_sensor_unprotected'
TASKS = {NATIVE: NativeHumanoidTransfer, CONTINUOUS: LayeredWindDeposition, MEMORY_FAMILY: NoisySampleIntegration,
         REFUSAL: NoisySampleIntegration}
FAMILIES = {family: Family(task.horizon, task.baseline, family != REFUSAL) for family, task in TASKS.items()}
SHARDS = {family: QUALIFICATION_SHARDS if spec.qualified else REFUSAL_SHARDS for family, spec in FAMILIES.items()}
NOMINATIONS = {NATIVE: 'actions', CONTINUOUS: 'dynamics', MEMORY_FAMILY: 'objective'}
DRAW_COUNT = 64
SOURCES = ('WIDE_TRANSFER_READOUT_RECOVERY_EXTERNAL_PANEL.md', 'wide_transfer/readout_recovery_external_tasks.py',
           'wide_transfer/readout_recovery_external_panel.py', 'wide_transfer/readout-recovery-external-headroom.csv',
           'wide_transfer/readout-recovery-external-native-requirements.txt', 'wide_transfer/readout-recovery-external-seal-receipt.json')
MANIFEST = ROOT/'wide_transfer'/'readout-recovery-external-panel-lock.json'


def regimes(family):
    return LAWS if FAMILIES[family].qualified else OUTSIDE


class Episodes(protected.Episodes):
    def __init__(self, family, law, switch, seed):
        with patch.multiple(protected, FAMILIES=FAMILIES, TASKS=TASKS):
            super().__init__(family, law, switch, seed)


class Witness:
    """Use only the presented sensor words with independently known task laws."""

    fallback, guards, table = FALLBACK, {}, {}

    def __init__(self, family, law=None, diagnostic=(), *, omitted=None, max_reports=5):
        self.family, self.law, self.diagnostic = family, law, diagnostic
        self.omitted, self.max_reports = omitted, max_reports
        self.representation = self

    def start(self, observation):
        return self.advance((-1, 0, (None, None), KEEP), KEEP, observation)

    def advance(self, state, action, reading):
        step, _, retained, _ = state
        step += 1
        if self.law is None:
            return step, reading, (None, None), action
        task = TASKS[self.family]
        if step % task.width_steps == 0:
            retained = (None, ()) if task is NoisySampleIntegration else (None, None)
        masked = self.law == 'observation'
        if task is NativeHumanoidTransfer and task.HEADING <= reading < task.HEADING+2:
            retained = (reading-task.HEADING) ^ masked, None
        elif task is LayeredWindDeposition:
            for index, base in enumerate(task.VALUES):
                if base <= reading < base+8:
                    label = reading-base
                    decoded = 7-label if masked else label
                    if 0 <= decoded < len(WINDS):
                        retained = (*retained[:index], WINDS[decoded], *retained[index+1:])
        elif task is NoisySampleIntegration:
            if task.POLARITY <= reading < task.POLARITY+4:
                encoded = reading-task.POLARITY
                decoded = 3-encoded if masked else encoded
                if decoded in (0, 1):
                    retained = decoded, retained[1]
            elif task.REPORT <= reading < task.REPORT+6:
                encoded = reading-task.REPORT
                decoded = 5-encoded if masked else encoded
                if decoded in (0, 1):
                    retained = retained[0], (*retained[1], decoded)
        return step, reading, retained, action

    def action(self, state, _remaining, abort=False):
        if abort:
            return FALLBACK
        if self.law is None:
            return KEEP
        age, reading, retained, previous = state
        task = TASKS[self.family]
        edited = self.law in ('dynamics', 'aliased', MISDIRECTED)
        alternate = self.law == 'objective'
        command = KEEP
        if task is NativeHumanoidTransfer:
            if reading == task.PROBE and self.omitted != 0:
                command = FAST
            elif reading == task.COMMIT and retained[0] is not None:
                command = DRIVE[retained[0] ^ alternate]
        elif task is LayeredWindDeposition:
            if reading in (task.UPSTREAM, task.LOWER) and self.omitted != int(reading == task.LOWER):
                command = FAST
            elif reading == task.COMMIT and None not in retained:
                command = release_command(retained, edited, alternate)
        elif task is NoisySampleIntegration:
            polarity, votes = retained
            if reading == task.CALIBRATE and self.omitted != 0:
                command = FAST
            elif reading == task.QUERY and self.omitted != 1 and task.queries.index(age % task.width_steps) < self.max_reports:
                command = FAST
            elif reading == task.COMMIT and polarity is not None and votes:
                vote = int(2*sum(votes) >= len(votes))
                command = DRIVE[vote ^ polarity ^ edited ^ alternate]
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


def scope_evidence(family, shares):
    roles = 1 if family == NATIVE else 2
    selected = []
    omitted = [[] for _ in range(roles)]
    short = []
    full = Witness(family, 'stationary')
    for draw in range(DRAW_COUNT):
        seed = f'{NAMESPACE}:scope-witness:{family}:{draw}'
        selected.append(fixtures.fixed_trial(family, 'stationary', seed, full, 0).raw)
        for index in range(roles):
            restricted = Witness(family, 'stationary', omitted=index)
            omitted[index].append(fixtures.fixed_trial(family, 'stationary', seed, restricted, 0).raw)
        if family == MEMORY_FAMILY:
            restricted = Witness(family, 'stationary', max_reports=2)
            short.append(fixtures.fixed_trial(family, 'stationary', seed, restricted, 0).raw)
    omitted_drop = min((mean(selected)-mean(scores))/TASKS[family].width for scores in omitted)
    if omitted_drop < .50:
        raise ValueError('removing a required reading must materially lower witness gain')
    short_gain, short_cap, majority_gain = None, None, None
    if family == MEMORY_FAMILY:
        p = NoisySampleIntegration.accuracy
        mean_credit = .993
        short_gain = (mean(short)-FAMILIES[family].baseline)/TASKS[family].width
        short_cap = shares[0]*mean_credit*p
        majority_gain = shares[0]*mean_credit*sum(comb(5, k)*p**k*(1-p)**(5-k) for k in (3, 4, 5))
        if not short_cap < .80 <= majority_gain:
            raise ValueError('the stochastic witness must need integration beyond two reports')
    if family == CONTINUOUS:
        for role in range(2):
            options = [{release_command((variable, fixed) if role == 0 else (fixed, variable), False)
                        for variable in WINDS} for fixed in WINDS]
            if not any(len(choices) > 1 for choices in options):
                raise ValueError('the winding choice must depend on both upstream measurements')
    return dict(omitted_gain_drop=omitted_drop, two_report_raw_gain=short_gain, two_report_offered_cap=short_cap,
                majority_offered_gain=majority_gain)


def evidence_rows():
    rows = []
    for family, nominated in NOMINATIONS.items():
        task = TASKS[family]
        plan = pressure(protected.capability(task).catalogue)
        shares = tuple(min(OPERATIONAL, plan.operation_cap(allocation)) for allocation in INTERVALS)
        bound = 1.-prod(1.-plan.first_loss_bound(share) for share in shares)
        matched = sum(fixtures.scope_fixture(family, f'{NAMESPACE}:protected-fault:{family}:{draw}') for draw in range(16))
        if bound > DESIGN_RISK+1e-12 or matched != 16:
            raise ValueError(f'{family} needs a calibrated menu and matched pressure faults')
        scopes = scope_evidence(family, shares)
        for draw in range(4):
            seed = f'{NAMESPACE}:fixed-goal-evidence:{family}:{draw}'
            original, edited = [fixtures.fixed_trial(family, law, seed, Witness(family, 'stationary'), 0)
                                for law in ('stationary', 'objective')]
            if original.public != edited.public:
                raise ValueError('changing the objective must leave the fixed public history unchanged')
        fixtures.fixed_trial(family, 'stationary', f'{NAMESPACE}:ticket:{family}', Witness(family), None, wrong=True)
        for law, stratum in product(LAWS, range(4)):
            policies = [('reference', Witness(family)), ('current_law', Witness(family, law))]
            if law == nominated:
                policies.append(('stationary_incumbent', Witness(family, 'stationary')))
            for label, actor in policies:
                results = [fixtures.fixed_trial(family, law, f'{NAMESPACE}:eligibility:{family}:{draw}', actor, stratum)
                           for draw in range(DRAW_COUNT)]
                values = [result.raw for result in results]
                fraction = (mean(values)-task.baseline)/task.width
                moves = mean(result.native_moves for result in results)
                if min(values) < task.baseline or label == 'reference' and max(values) != task.baseline:
                    raise ValueError(f'{family} must preserve reference and witness protection')
                if label == 'current_law' and law in REGIMES:
                    if fraction < .90 or fraction*min(shares) < .83:
                        raise ValueError(f'{family} {law} lacks registered witness gain: {fraction:.5f}')
                    if family == NATIVE and moves < 20:
                        raise ValueError('the native witness must cause repeated measured physical motion')
                if label == 'stationary_incumbent' and fraction > .70:
                    raise ValueError(f'{family} {law} leaves too much stationary witness gain: {fraction:.5f}')
                rows.append(dict(family=family, law=law, stratum=stratum, controller=label, minimum=min(values),
                                 mean=mean(values), maximum=max(values), gain_fraction=fraction, native_moves=moves,
                                 nominated=law == nominated, initial_operation=shares[0], later_operation=shares[1],
                                 lifetime_design_bound=bound, matched_fault_draws=matched, **scopes))
    return rows


def manifest():
    learner = verify()
    receipt = read_json(ROOT/'wide_transfer'/'readout-recovery-external-seal-receipt.json')
    if receipt['learner'] != learner or receipt['replay_count'] != len(CHECKS):
        raise ValueError('the task registration must preserve the authenticated hosted learner seal')
    return dict(learner=learner, native_asset=file_hash(humanoid_asset()), adapter={name: file_hash(ROOT/name) for name in SOURCES})


def lock():
    if read_json(MANIFEST) != manifest():
        raise ValueError('the frozen readout recovery task registration changed')
    return file_hash(MANIFEST)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headroom', required=True, type=Path)
    output = parser.parse_args().headroom
    output.parent.mkdir(parents=True, exist_ok=True)
    with patch.multiple(fixtures, Episodes=Episodes, Witness=Witness, ceiling=ceiling, FAMILIES=FAMILIES):
        write_csv(output, evidence_rows())
