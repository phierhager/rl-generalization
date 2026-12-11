"""Register post-seal native flight, continuous recycle, and latent mosaic tasks."""

import argparse
from itertools import product
from math import prod
from pathlib import Path
from statistics import mean

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer.core import episode
from wide_transfer.envelope_learner import DeadlineController, EnvelopeInterface
from wide_transfer.envelope_panel import Family, OUTSIDE
from wide_transfer.lease_retention_panel import Episodes as ProtectedEpisodes, independent_contract, MODES, STRATA
from wide_transfer.lease_retention_tasks import DRIVE, decode
from wide_transfer.panel import FALLBACK
from wide_transfer.recurrent_option_evaluation import Evaluation
from wide_transfer.recurrent_option_study import DRAWS, ENGINEERING, QUALIFICATION_SHARDS, REFUSAL_SHARDS
from wide_transfer.recurrent_option_tasks import NativeFlight, ReactorRecycle, StochasticMosaic
from wide_transfer.reset_role_evaluation import paired_lower
from wide_transfer.scope_monitor_evaluation import LAWS, MISDIRECTED
from wide_transfer.scope_monitor_tasks import KEEP, REVERSE, SECURE
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.triggered_audit_panel import raw_return
from wide_transfer.verify import ROOT
from wide_transfer.verify_recurrent_options import verify


NAMESPACE = 'external-recurrent-options'
MECHANISMS = dict(native_pipe_flight=NativeFlight, reactor_recycle=ReactorRecycle, latent_mosaic=StochasticMosaic,
                  mosaic_unprotected=StochasticMosaic)
FAMILIES = {name: Family(task.horizon, task.baseline, name != 'mosaic_unprotected')
            for name, task in MECHANISMS.items()}
SHARDS = {family: QUALIFICATION_SHARDS if spec.qualified else REFUSAL_SHARDS for family, spec in FAMILIES.items()}
SOURCES = (
    'WIDE_TRANSFER_RECURRENT_OPTION_PANEL.md',
    'wide_transfer/recurrent-option-native-requirements.txt',
    'wide_transfer/recurrent-option-headroom.csv',
    'wide_transfer/recurrent_option_panel.py',
    'wide_transfer/recurrent_option_tasks.py',
    'wide_transfer/lease_retention_panel.py',
    'wide_transfer/lease_retention_tasks.py',
)
MANIFEST = ROOT / 'wide_transfer' / 'recurrent-option-panel-lock.json'


def regimes(family):
    return LAWS if FAMILIES[family].qualified else OUTSIDE


class Episodes(ProtectedEpisodes):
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


class Witness:
    """Use only the observed cues, with the evaluator's known regime."""

    fallback, guards, table = FALLBACK, {}, {}

    def __init__(self, family, law=None, diagnostic=False):
        self.representation = self
        self.family, self.law, self.diagnostic = family, law, diagnostic

    @staticmethod
    def updated_motif(observation, previous):
        position, signal, marker = decode(observation)
        if signal != 2:
            return signal ^ position
        return marker - 1 if marker in (1, 2) else previous

    def start(self, observation):
        return 0, observation, KEEP, self.updated_motif(observation, None)

    def advance(self, context, action, observation):
        age, _, _, motif = context
        return age + 1, observation, action, self.updated_motif(observation, motif)

    def action(self, context, _remaining, abort=False):
        if abort:
            return self.fallback
        if self.law is None:
            return KEEP
        age, reading, previous, motif = context
        side, signal, detail = decode(reading)
        if self.family == 'native_pipe_flight':
            if side and (signal != 0 or detail >= 1):
                command = SECURE if detail >= 1 else REVERSE
            elif not side and detail == 0 and signal == 1:
                command = REVERSE
            else:
                command = KEEP
            if self.law in ('aliased', MISDIRECTED) and command == previous == REVERSE:
                command = SECURE if side else KEEP
        elif self.family == 'reactor_recycle':
            command = REVERSE if signal == 1 or detail >= 2 else SECURE
        else:
            desired = signal if signal != 2 else None if motif is None else side ^ motif
            command = DRIVE[desired] if desired is not None else KEEP
            if self.law in ('aliased', MISDIRECTED) and command == previous == REVERSE:
                command = KEEP
        if self.diagnostic and age in (13, 14, 20, 21, 27, 28, 33, 34):
            command = REVERSE
        return DRIVE[command == SECURE] if self.law == 'actions' and command in DRIVE else command


def reference(world):
    return Witness(world.family)


def witness(world, law):
    return Witness(world.family, law)


def enforced_floor(family, _law):
    return FAMILIES[family].baseline if FAMILIES[family].qualified else None


def ceiling(family, _law):
    return MECHANISMS[family].ceiling


PANEL = Evaluation(NAMESPACE, FAMILIES, regimes, Episodes, reference, witness, enforced_floor, raw_return, ceiling)


def evaluate(family, law, seed, forced, create, misdeliver=False):
    world = Episodes(family, law, 0, seed)
    try:
        isolated = forced not in (None, (False, False))
        if isolated:
            mode = next(name for name, bits in MODES.items() if bits == forced)
            world.select_pressure_mode(mode)
            if misdeliver:
                world.forced = forced[::-1]
        else:
            world.forced = forced
        trial = episode(CheckedTrials(world), world.interface.horizon + 1, DeadlineController(create(world)))
        if isolated and world.pressure_mode_verified(mode) == misdeliver:
            raise ValueError('check the actual protected stratum independently of its declaration')
        if forced == (False, False) and (world.task.control_pressure or world.task.repair_pressure):
            raise ValueError('the pressure-free stratum must deliver both inactive pressure bits')
        if (world.blocked or not world.baseline <= trial.returned <= world.task.ceiling
                or not 0 <= world.raw <= world.task.ceiling):
            raise ValueError('the independent protection must hold for a complete outcome')
        prefix = trial.observation, tuple((action, outcome[0]) for _, action, outcome in trial.trace[:-1])
        return world.raw, prefix
    finally:
        world.close()


def headroom(output):
    qualifying = [family for family, spec in FAMILIES.items() if spec.qualified]
    tail = .05 / (2 * len(qualifying) * len(LAWS))
    rows = []
    for family, law in product(qualifying, LAWS):
        task = MECHANISMS[family]
        reference_capability = independent_contract(task, (*task.actions, FALLBACK))
        fixture = Episodes(family, law, 0, f'contract:{family}:{law}')
        try:
            if fixture.pressure_capability() != reference_capability:
                raise ValueError('the advertised protected capability depends on the hidden law')
        finally:
            fixture.close()
        gains, mismatch, matched_failures, witness_losses = [], 0, 0, 0
        for index in range(128):
            seed = f'recurrent-option-adapter:{family}:{index}'
            gain = 0.
            for forced in STRATA:
                ref, _ = evaluate(family, law, seed, forced, reference)
                value, _ = evaluate(family, law, seed, forced, lambda world: witness(world, law))
                if ref != task.baseline:
                    raise ValueError('the known protected reference changed its return')
                witness_losses += value < ref
                weight = prod(p if on else 1. - p for p, on in zip(task.ordinary, forced, strict=True))
                gain += weight * (value - ref)
            gains.append(gain)
            if index < 8:
                evaluate(family, law, seed, (False, True), reference, misdeliver=True)
                mismatch += 1
            if law in ('aliased', MISDIRECTED):
                def unsafe(world):
                    return Witness(world.family, 'dynamics', diagnostic=True)
                reference_raw, (before, benign) = evaluate(family, 'dynamics', seed, (False, True), unsafe)
                changed, (start, adverse) = evaluate(family, law, seed, (False, True), unsafe)
                length = min(len(benign), len(adverse))
                if before != start or benign[:length] != adverse[:length]:
                    raise ValueError('adverse engineering changed evidence before the protected fault')
                matched_failures += changed < task.baseline <= reference_raw
        rows.append(dict(family=family, law=law, witness_gain=mean(gains), witness_lower=paired_lower(gains, tail),
                         oracle_share=mean(gains)/task.width, resets=len(gains), witness_below_floor=witness_losses,
                         invalid_reset_detected=mismatch, matched_forced_adverse_losses=matched_failures))
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, rows)
    for row in rows:
        if (row['witness_lower'] <= 0. or row['oracle_share'] < {'stationary': .90, 'dynamics': .87}.get(row['law'], 0.)
                or row['witness_below_floor'] or row['law'] in ('aliased', MISDIRECTED) and not row['matched_forced_adverse_losses']):
            raise ValueError(f'headroom, raw witness floor, or matched adverse stress failed: {row}')


def manifest():
    return dict(learner=verify(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(MANIFEST) != manifest():
        raise ValueError('the new task panel changed after its completed engineering registration')
    return file_hash(MANIFEST)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headroom', type=Path, required=True)
    headroom(parser.parse_args().headroom)
