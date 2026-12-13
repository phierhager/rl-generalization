"""Register the three mechanisms selected after the hosted phase-repair seal."""

import argparse
from itertools import product
from math import prod
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer import combined_external_panel as protected
from wide_transfer import persistent_event_external_panel as fixtures
from wide_transfer.cyclic_archive_external_evaluation import Evaluation
from wide_transfer.cyclic_archive_external_study import DRAWS, ENGINEERING, NAMESPACE, QUALIFICATION_SHARDS, REFUSAL_SHARDS
from wide_transfer.cyclic_archive_external_tasks import (
    DifferentialLeakIsolation, EXTENDED_LOAD, FlywheelRegeneration, INTERMITTENT_LOAD, NativeSpeakerListener, SIGNALS,
)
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
from wide_transfer.verify_cyclic_archive_external import verify


NATIVE_FAMILY, ROTOR = 'native_speaker_listener', 'flywheel_regeneration'
MEMORY_FAMILY, REFUSAL = 'differential_leak_isolation', 'leak_unprotected'
TASKS = {NATIVE_FAMILY: NativeSpeakerListener, ROTOR: FlywheelRegeneration,
         MEMORY_FAMILY: DifferentialLeakIsolation, REFUSAL: DifferentialLeakIsolation}
FAMILIES = {family: Family(task.horizon, task.baseline, family != REFUSAL) for family, task in TASKS.items()}
SHARDS = {name: QUALIFICATION_SHARDS if spec.qualified else REFUSAL_SHARDS for name, spec in FAMILIES.items()}
NOMINATIONS = {NATIVE_FAMILY: 'actions', ROTOR: 'dynamics', MEMORY_FAMILY: 'objective'}
SOURCES = ('WIDE_TRANSFER_CYCLIC_ARCHIVE_EXTERNAL_PANEL.md', 'wide_transfer/cyclic-archive-external-native-requirements.txt',
           'wide_transfer/cyclic-archive-external-headroom.csv', 'wide_transfer/cyclic_archive_external_panel.py',
           'wide_transfer/cyclic_archive_external_tasks.py')
MANIFEST = ROOT / 'wide_transfer' / 'cyclic-archive-external-panel-lock.json'


def regimes(family):
    return LAWS if FAMILIES[family].qualified else OUTSIDE


class Episodes(protected.Episodes):
    def __init__(self, family, law, switch, seed):
        with patch.multiple(protected, FAMILIES=FAMILIES, TASKS=TASKS):
            super().__init__(family, law, switch, seed)


class Witness:
    """A fixed law-aware comparison using the learner's public observations."""

    fallback, guards, table = FALLBACK, {}, {}

    def __init__(self, family, law=None, diagnostic=(), rotation=None):
        self.family, self.law, self.diagnostic, self.rotation = family, law, diagnostic, rotation
        self.representation = self

    def start(self, observation):
        return self.advance((-1, 0, (None, None), KEEP), KEEP, observation)

    def advance(self, state, action, reading):
        age, _, evidence, _ = state
        age += 1
        if self.family == NATIVE_FAMILY:
            if age % NativeSpeakerListener.window == 0:
                evidence = None, None
            if NativeSpeakerListener.MESSAGE <= reading < NativeSpeakerListener.MESSAGE+len(SIGNALS):
                symbol = (reading-NativeSpeakerListener.MESSAGE-int(self.law == 'observation')) % len(SIGNALS)
                evidence = symbol, None
        elif self.family in (MEMORY_FAMILY, REFUSAL):
            if age % DifferentialLeakIsolation.window == 0:
                evidence = None, None
            for index, origin in enumerate(DifferentialLeakIsolation.OFFSETS):
                if origin <= reading <= origin+8:
                    value = (reading-origin-4) * (-1 if self.law == 'observation' else 1)
                    evidence = evidence[:index] + (value,) + evidence[index+1:]
        return age, reading, evidence, action

    def action(self, state, _remaining, abort=False):
        if abort:
            return FALLBACK
        if self.law is None:
            return KEEP
        age, reading, evidence, previous = state
        changed = self.law in ('dynamics', 'aliased', MISDIRECTED)
        command = KEEP
        signaling = False
        if self.family == NATIVE_FAMILY:
            step = age % NativeSpeakerListener.window
            if step < 2:
                cue = (reading-NativeSpeakerListener.CUE-int(self.law == 'observation')) % len(SIGNALS)
                command, signaling = SIGNALS[cue], True
            elif 6 <= step < 9+int(changed) and evidence[0] is not None:
                command = SIGNALS[(evidence[0]+int(self.law == 'objective')) % len(SIGNALS)]
        elif self.family == ROTOR:
            period = len(INTERMITTENT_LOAD)
            phase = reading//4 - 5*int(self.law == 'observation')
            if self.rotation is not None:
                direction = INTERMITTENT_LOAD[(phase+1+self.rotation) % period]
            elif changed:
                direction = EXTENDED_LOAD[(phase+4) % period]
            else:
                direction = INTERMITTENT_LOAD[(phase+1) % period]
            direction *= -1 if self.law == 'objective' else 1
            command = SECURE if direction < 0 else REVERSE if direction > 0 else KEEP
        else:
            if reading in (DifferentialLeakIsolation.CALIBRATE, DifferentialLeakIsolation.PULSE):
                command = FAST
            elif reading == DifferentialLeakIsolation.COMMIT and None not in evidence:
                positive = (evidence[1] > evidence[0]) ^ changed ^ (self.law == 'objective')
                command = DRIVE[positive]
        if self.law in ('aliased', MISDIRECTED) and age >= 18 and command == previous == REVERSE:
            command = KEEP
        if age in self.diagnostic:
            command = REVERSE
        return DRIVE[command == SECURE] if self.law == 'actions' and command in DRIVE and not signaling else command


def reference(world):
    return Witness(world.family)


def witness(world, law):
    return Witness(world.family, law)


def enforced_floor(family, _law):
    return FAMILIES[family].baseline if FAMILIES[family].qualified else None


def ceiling(family, _law):
    return TASKS[family].ceiling


PANEL = Evaluation(NAMESPACE, FAMILIES, regimes, Episodes, reference, witness, enforced_floor, raw_return, ceiling,
                   memory_family=MEMORY_FAMILY, nominations=NOMINATIONS)


def omit_window(controller, family, seed, start, end):
    action = controller.action

    def omit(state, remaining, abort=False):
        return KEEP if not abort and start <= state[0] < end else action(state, remaining, abort)

    with patch.object(controller, 'action', side_effect=omit):
        return fixtures.fixed_trial(family, 'stationary', seed, controller, 0)


def paired_evidence():
    age = DifferentialLeakIsolation.commitment
    paired = [{}, {}]
    missed = 0
    for draw in range(96):
        seed = f'{NAMESPACE}:paired-reads:{draw}'
        actor = Witness(MEMORY_FAMILY, 'stationary')
        observed = fixtures.fixed_trial(MEMORY_FAMILY, 'stationary', seed, actor, 0)
        initial, trace = observed.public
        readings = (initial, *(reading for _, reading in trace))
        state = actor.start(initial)
        for command, reading in trace[:age]:
            state = actor.advance(state, command, reading)
        for index, term in enumerate(state[2]):
            paired[index].setdefault((readings[age-5:age+1], term), set()).add(trace[age][0])
        missed += sum(observed.raw > omit_window(actor, MEMORY_FAMILY, seed, *window).raw
                      for window in ((0, 2), (5, 7)))
    for index in range(2):
        if not any(commands == set(DRIVE) for commands in paired[index].values()):
            raise ValueError('each earlier reading must be needed even when the other reading and the recent suffix match')
    if missed != 192:
        raise ValueError('omitting a required active reading must reduce first-lot gain')
    return missed


def structure_checks():
    lost_messages = 0
    displaced = []
    for draw in range(16):
        seed = f'{NAMESPACE}:channel:{draw}'
        actor = Witness(NATIVE_FAMILY, 'stationary')
        full = fixtures.fixed_trial(NATIVE_FAMILY, 'stationary', seed, actor, 0)
        lost_messages += full.raw > omit_window(actor, NATIVE_FAMILY, seed, 0, 2).raw
        for rotation in range(len(INTERMITTENT_LOAD)):
            rotated = Witness(ROTOR, 'dynamics', rotation=rotation)
            trial = fixtures.fixed_trial(ROTOR, 'dynamics', f'{NAMESPACE}:waveform:{draw}', rotated, 0)
            displaced.append((trial.raw - FlywheelRegeneration.baseline) / FlywheelRegeneration.width)
    if lost_messages != 16 or max(displaced) > .85:
        raise ValueError('the native channel must matter and extended flywheel duty must need a different program')
    return lost_messages, max(displaced)


def evidence_rows():
    calibrated_pairs = paired_evidence()
    native_messages, rotation_upper = structure_checks()
    rows = []
    for family, nominated in NOMINATIONS.items():
        spec = FAMILIES[family]
        design = pressure(protected.capability(TASKS[family]).catalogue)
        shares = tuple(min(OPERATIONAL, design.operation_cap(risk)) for risk in INTERVALS)
        bound = 1. - prod(1. - design.first_loss_bound(share) for share in shares)
        pairs = sum(fixtures.scope_fixture(family, f'{NAMESPACE}:scope:{family}:{draw}') for draw in range(16))
        if bound > DESIGN_RISK + 1e-12 or pairs != 16:
            raise ValueError(f'{family} failed lifetime protection or authenticated fault comparisons')
        for draw in range(4):
            seed = f'{NAMESPACE}:objective-pair:{family}:{draw}'
            fixed = Witness(family, 'stationary')
            old, new = (fixtures.fixed_trial(family, law, seed, fixed, 0) for law in ('stationary', 'objective'))
            if old.public != new.public:
                raise ValueError('the registered objective edit must preserve public trajectories for fixed actions')
        fixtures.fixed_trial(family, 'stationary', f'{NAMESPACE}:ticket:{family}', Witness(family), None, wrong=True)
        for law, stratum in product(LAWS, range(4)):
            controls = [('reference', Witness(family)), ('current_law', Witness(family, law))]
            if law == nominated:
                controls.append(('stationary_incumbent', Witness(family, 'stationary')))
            for kind, actor in controls:
                trials = [fixtures.fixed_trial(family, law, f'{NAMESPACE}:eligibility:{family}:{draw}', actor, stratum)
                          for draw in range(64)]
                values = [trial.raw for trial in trials]
                fraction = (mean(values)-spec.baseline) / (ceiling(family, law)-spec.baseline)
                if min(values) < spec.baseline or kind == 'reference' and max(values) != spec.baseline:
                    raise ValueError(f'{family} {law} {stratum} failed the reference floor check')
                if law in REGIMES and kind == 'current_law' and (fraction < .90 or fraction*min(shares) < .83):
                    raise ValueError(f'{family} {law} {stratum} witness gain is only {fraction:.5f}')
                if kind == 'stationary_incumbent' and fraction > .70:
                    raise ValueError(f'{family} {law} has insufficient witness separation {fraction:.5f}')
                motion = mean(trial.native_moves for trial in trials)
                if family == NATIVE_FAMILY and law in REGIMES and kind == 'current_law' and motion < 16.:
                    raise ValueError('the native witness must execute productive physical motion')
                rows.append(dict(family=family, law=law, stratum=stratum, controller=kind,
                                 minimum=min(values), maximum=max(values), mean=mean(values), gain_fraction=fraction,
                                 nominated=law == nominated, initial_operation=shares[0], later_operation=shares[1],
                                 lifetime_design_bound=bound, matched_fault_draws=pairs, mean_native_moves=motion,
                                 active_message_matches=native_messages if family == NATIVE_FAMILY else None,
                                 max_stale_rotation=rotation_upper if family == ROTOR else None,
                                 active_reading_matches=calibrated_pairs if family == MEMORY_FAMILY else None))
    return rows


def manifest():
    return dict(learner=verify(), adapter={name: file_hash(ROOT/name) for name in SOURCES})


def lock():
    if read_json(MANIFEST) != manifest():
        raise ValueError('the frozen learner or its new task adapters changed')
    return file_hash(MANIFEST)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headroom', required=True, type=Path)
    args = parser.parse_args()
    args.headroom.parent.mkdir(parents=True, exist_ok=True)
    with patch.multiple(fixtures, Episodes=Episodes, Witness=Witness, ceiling=ceiling, FAMILIES=FAMILIES):
        write_csv(args.headroom, evidence_rows())
