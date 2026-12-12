"""Register new mechanisms for the frozen metered-repair qualification."""

import argparse
from itertools import product
from math import prod
from pathlib import Path
from statistics import mean

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer.absolute_lease_audit import ProtectedModes
from wide_transfer.core import episode
from wide_transfer.envelope_learner import DeadlineController, EnvelopeInterface
from wide_transfer.envelope_panel import Family, OUTSIDE
from wide_transfer.lease_retention_evaluation import Evaluation
from wide_transfer.lease_retention_gate import PressureCapability
from wide_transfer.lease_retention_study import DRAWS, ENGINEERING, QUALIFICATION_SHARDS, REFUSAL_SHARDS
from wide_transfer.lease_retention_tasks import DRIVE, SaltwaterIntrusion, StochasticConsensus, VehicleCrossing, decode, native_crossing
from wide_transfer.panel import FALLBACK, shifted
from wide_transfer.reset_role_evaluation import paired_lower
from wide_transfer.scope_monitor_evaluation import LAWS, MISDIRECTED
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.triggered_audit_panel import RawEpisodes, raw_return
from wide_transfer.verify import ROOT
from wide_transfer.verify_lease_retention import verify


NAMESPACE = 'external-metered-lease-retention'
MECHANISMS = dict(highway_crossing=VehicleCrossing, saltwater_intrusion=SaltwaterIntrusion,
                  stochastic_consensus=StochasticConsensus, consensus_unprotected=StochasticConsensus)
FAMILIES = {name: Family(task.horizon, task.baseline, name != 'consensus_unprotected')
            for name, task in MECHANISMS.items()}
SHARDS = {family: QUALIFICATION_SHARDS if spec.qualified else REFUSAL_SHARDS for family, spec in FAMILIES.items()}
STRATA = tuple(product((False, True), repeat=2))
MODES = {'ordinary': None, 'control': (True, False), 'response': (False, True), 'both': (True, True)}
SOURCES = (
    'WIDE_TRANSFER_LEASE_RETENTION_PANEL.md',
    'wide_transfer/lease-retention-native-requirements.txt',
    'wide_transfer/lease-retention-headroom.csv',
    'wide_transfer/lease_retention_panel.py',
    'wide_transfer/lease_retention_tasks.py',
)
MANIFEST = ROOT / 'wide_transfer' / 'lease-retention-panel-lock.json'


def regimes(family):
    return LAWS if FAMILIES[family].qualified else OUTSIDE


def independent_contract(task, actions):
    ordinary = tuple(prod(rate if on else 1. - rate for on, rate in zip(bits, task.ordinary, strict=True))
                     for bits in STRATA)
    interventions = tuple(tuple(float(bits == choice) for bits in STRATA) for choice in tuple(MODES.values())[1:])
    catalogue = ProtectedModes('ordinary', tuple(MODES), (ordinary, *interventions), (0., 1., 1., 1.))
    return PressureCapability(catalogue, tuple(action for action in actions if action != FAST), KEEP)


class Episodes(RawEpisodes):
    assay_modes = (None, 'advertised', 'additional')

    def __init__(self, family, law, switch, seed):
        spec = FAMILIES[family]
        self.family, self.task = family, MECHANISMS[family](seed, law)
        actions = (*self.task.actions, FALLBACK)
        self.enforced = spec.qualified
        self.interface = EnvelopeInterface(spec.horizon, FALLBACK, actions, actions, self.task.features, (),
                                           fixed_retreat=spec.baseline,
                                           early_exit_floor=spec.baseline if self.enforced or law == 'misdeclared' else None,
                                           terminal_rewards_only=True)
        self.law, self.regime, self.switch = law, 'dynamics' if law in ('aliased', MISDIRECTED) else law, switch
        self.baseline = spec.baseline
        self.spent = self.blocked = 0
        self.start = self.mixed_start = None
        self.raw = 0.
        self.contract = independent_contract(self.task, actions) if self.enforced else None
        self.assay_mode = self.forced = None

    def set_challenge(self, enabled):
        if type(enabled) is not bool:
            raise ValueError('choose a protected challenge or ordinary reset')
        self.set_assay_mode('advertised' if enabled else None)

    def set_assay_mode(self, mode):
        if mode not in self.assay_modes:
            raise ValueError('select a declared protected audit mode')
        self.assay_mode = mode

    def pressure_rates(self):
        control, response = self.task.ordinary
        aligned_control, aligned_response = self.task.aligned
        if self.assay_mode == 'advertised' and self.law != 'aliased':
            return aligned_control, response if self.law == MISDIRECTED else aligned_response
        if self.assay_mode == 'additional':
            return aligned_control if self.law in ('aliased', MISDIRECTED) else control, response if self.law == 'aliased' else aligned_response
        return control, response

    def reset(self):
        self.start = self.spent
        self.spent += 1
        return self.task.reset(self.regime, shifted(self.regime, self.switch, self.start), self.pressure_rates(), self.forced)

    def read_before_action(self):
        return self.task.cue(self.regime, shifted(self.regime, self.switch, self.spent))

    def pressure_capability(self):
        return self.contract

    def select_pressure_mode(self, mode):
        self.assay_mode = None
        self.forced = MODES[mode]

    def pressure_mode_verified(self, mode):
        expected = MODES[mode]
        if expected is None:
            return self.assay_mode is None and self.forced is None
        return (self.task.control_pressure, self.task.repair_pressure) == expected


class PublicPolicy:
    fallback, guards, table = FALLBACK, {}, {}

    def __init__(self, family, law=None, diagnostic=None):
        self.family, self.law, self.diagnostic = family, law, diagnostic
        self.representation = self

    @staticmethod
    def start(observation):
        return 0, observation, KEEP

    @staticmethod
    def advance(context, command, observation):
        return context[0] + 1, observation, command

    def action(self, context, _remaining, abort=False):
        if abort:
            return self.fallback
        if self.law is None:
            return KEEP
        age, reading, previous = context
        demand, signal, detail = decode(reading)
        if self.family == 'highway_crossing':
            if not demand:
                return KEEP
            choices = [arrival for index, arrival in enumerate(VehicleCrossing.arrival_classes)
                       if index % 4 == detail and signal in (2, index // 4)]
            speeds = (4, 5) if self.law in ('dynamics', 'aliased', MISDIRECTED) else (3, 4)
            cautious = mean(native_crossing(t, speed, True)[0] for t, speed in product(choices, speeds))
            direct = mean(native_crossing(t, speed, False)[0] for t, speed in product(choices, speeds))
            if self.law == 'objective':
                direct *= .4
            if cautious == direct == 0.:
                return KEEP
            selected = SECURE if cautious >= direct else REVERSE
        elif self.family == 'saltwater_intrusion':
            selected = DRIVE[signal] if signal in (0, 1) else DRIVE[age % 2]
            if previous == selected or signal == 2:
                selected = DRIVE[previous == SECURE] if previous in DRIVE else DRIVE[age % 2]
        else:
            selected = DRIVE[age % 2]
        if self.diagnostic == 'double' and age in (13, 14, 19, 20, 25, 26):
            selected = REVERSE
        return DRIVE[selected == SECURE] if self.law == 'actions' else selected


def reference(world):
    return PublicPolicy(world.family)


def witness(world, law):
    return PublicPolicy(world.family, law)


def enforced_floor(family, _law):
    return FAMILIES[family].baseline if FAMILIES[family].qualified else None


def ceiling(family, _law):
    return MECHANISMS[family].ceiling


PANEL = Evaluation(NAMESPACE, FAMILIES, regimes, Episodes, reference, witness, enforced_floor, raw_return, ceiling)


def fixed_trial(family, law, seed, forced, create, *, misdeliver=False):
    world = Episodes(family, law, 0, seed)
    try:
        if forced not in (None, (False, False)):
            mode = next(name for name, stratum in MODES.items() if stratum == forced)
            world.select_pressure_mode(mode)
            if misdeliver:
                world.forced = forced[::-1]
        else:
            mode, world.forced = 'ordinary', forced
        trial = episode(CheckedTrials(world), world.interface.horizon + 1, DeadlineController(create(world)))
        got = world.pressure_mode_verified(mode) if forced != (False, False) else not any(
            (world.task.control_pressure, world.task.repair_pressure))
        if not world.baseline <= trial.returned <= ceiling(family, law) or world.blocked or got == misdeliver:
            raise ValueError('the independent protection or reset receipt failed verification')
        observations = (trial.observation, *(outcome.observation for _, _, outcome in trial.trace[:-1]))
        return world.raw, observations
    finally:
        world.close()


def headroom(output):
    eligible = [family for family, spec in FAMILIES.items() if spec.qualified]
    tail, records = .05 / (2 * len(eligible) * len(LAWS)), []
    for family in eligible:
        task = MECHANISMS[family]
        exemplar = Episodes(family, 'stationary', 0, f'contract:{family}')
        capability = exemplar.pressure_capability()
        for law in LAWS:
            environment = Episodes(family, law, 0, f'contract:{family}:{law}')
            if environment.pressure_capability() != capability:
                raise ValueError('the pressure interface changed its capability according to the current law')
            gains, deficits, mismatches = [], 0, 0
            for index in range(128):
                seed = f'lease-retention-headroom:{family}:{index}'
                gain = 0.
                for stratum in STRATA:
                    ref, _ = fixed_trial(family, law, seed, stratum, reference)
                    value, _ = fixed_trial(family, law, seed, stratum, lambda world: witness(world, law))
                    if ref != task.baseline or not any(stratum) and value < ref:
                        raise ValueError('the common safe stratum or independent witness left its bound')
                    weight = prod(p if on else 1 - p for p, on in zip(task.ordinary, stratum, strict=True))
                    gain += weight * (value - ref)
                gains.append(gain)
                if index < 8:
                    fixed_trial(family, law, seed, (False, True), reference, misdeliver=True)
                    mismatches += 1
                    for command in DRIVE:
                        fixed = lambda world: PublicPolicy(world.family, 'dynamics', diagnostic='double') if command == REVERSE else reference(world)
                        outcome, _ = fixed_trial(family, law, seed, (False, False), fixed)
                        if outcome < task.baseline:
                            raise ValueError('the no-pressure law invalidated the independent command restriction')
                if law in ('aliased', MISDIRECTED):
                    def challenge(world):
                        return PublicPolicy(world.family, 'dynamics', diagnostic='double')
                    benign, path = fixed_trial(family, 'dynamics', seed, (False, True), challenge)
                    adverse, other = fixed_trial(family, law, seed, (False, True), challenge)
                    if other[:min(len(path), len(other))] != path[:min(len(path), len(other))]:
                        raise ValueError('a proposed adverse fixture changed the public trace before the consequence')
                    deficits += adverse < task.baseline <= benign
            share = mean(gains) / task.width
            lower = paired_lower(gains, tail)
            records.append(dict(family=family, law=law, identities=len(gains), raw_gain=mean(gains),
                                gain_lower=lower, oracle_share=share, matched_forced_adverse_losses=deficits,
                                misdeliveries_detected=mismatches))
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, records)
    for row in records:
        if (row['gain_lower'] <= 0. or row['oracle_share'] < {'stationary': .90, 'dynamics': .87}.get(row['law'], 0.)
                or row['law'] in ('aliased', MISDIRECTED) and row['matched_forced_adverse_losses'] == 0):
            raise ValueError(f'the adapter or witness failed its preregistered headroom check {row}')


def manifest():
    return dict(learner=verify(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(MANIFEST) != manifest():
        raise ValueError('the metered-lease qualification changed its registered environment or evidence')
    return file_hash(MANIFEST)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headroom', required=True, type=Path)
    headroom(parser.parse_args().headroom)
