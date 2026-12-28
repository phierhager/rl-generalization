"""Register held-out particle coordination, thermal storage, and acoustic localization."""

import argparse
from itertools import product
from math import prod
from pathlib import Path
from statistics import mean

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer.core import episode
from wide_transfer.envelope_learner import DeadlineController, EnvelopeInterface
from wide_transfer.envelope_panel import Family, OUTSIDE
from wide_transfer.lease_retention_panel import Episodes as ProtectedEpisodes, MODES, STRATA, independent_contract
from wide_transfer.lease_retention_tasks import DRIVE, decode
from wide_transfer.panel import FALLBACK, REGIMES
from wide_transfer.recurrent_service_evaluation import Evaluation
from wide_transfer.recurrent_service_online import ARMS, service_allocation
from wide_transfer.recurrent_service_study import DRAWS, ENGINEERING, QUALIFICATION_SHARDS, REFUSAL_SHARDS
from wide_transfer.recurrent_service_tasks import AcousticArray, ParticleCoverage, PhaseBuffer
from wide_transfer.reset_role_evaluation import paired_lower
from wide_transfer.scope_monitor_evaluation import LAWS, MISDIRECTED
from wide_transfer.scope_monitor_tasks import KEEP, REVERSE, SECURE
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.triggered_audit_panel import raw_return
from wide_transfer.verify import ROOT
from wide_transfer.verify_recurrent_service import verify


NAMESPACE = 'external-risk-capped-recurrent-service'
MECHANISMS = dict(particle_coverage=ParticleCoverage, phase_buffer=PhaseBuffer, acoustic_array=AcousticArray,
                  acoustic_unprotected=AcousticArray)
FAMILIES = {family: Family(task.horizon, task.baseline, family != 'acoustic_unprotected')
            for family, task in MECHANISMS.items()}
SHARDS = {family: QUALIFICATION_SHARDS if spec.qualified else REFUSAL_SHARDS for family, spec in FAMILIES.items()}
SOURCES = ('WIDE_TRANSFER_RECURRENT_SERVICE_PANEL.md', 'wide_transfer/recurrent-service-native-requirements.txt',
           'wide_transfer/recurrent-service-headroom.csv', 'wide_transfer/recurrent_service_panel.py',
           'wide_transfer/recurrent_service_tasks.py', 'wide_transfer/lease_retention_panel.py',
           'wide_transfer/lease_retention_tasks.py')
MANIFEST = ROOT / 'wide_transfer' / 'recurrent-service-panel-lock.json'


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
    """Apply public feedback under the evaluator's known current law."""

    fallback, guards, table = FALLBACK, {}, {}

    def __init__(self, family, law=None, diagnostic=False):
        self.representation = self
        self.family, self.law, self.diagnostic = family, law, diagnostic

    @staticmethod
    def start(observation):
        return 0, observation, KEEP

    @staticmethod
    def advance(context, action, observation):
        return context[0]+1, observation, action

    def action(self, context, _remaining, abort=False):
        if abort:
            return self.fallback
        if self.law is None:
            return KEEP
        age, reading, previous = context
        side, indicator, detail = decode(reading)
        if self.family == 'particle_coverage':
            command = DRIVE[not side] if detail else KEEP
        elif self.family == 'phase_buffer':
            command = REVERSE if side or indicator == 1 else SECURE
        else:
            command = DRIVE[side if indicator == 2 else indicator]
        if self.law in ('aliased', MISDIRECTED) and command == previous == REVERSE:
            command = KEEP
        if self.diagnostic and age in (19, 20, 30, 31, 39, 40):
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


def fixed_trial(family, law, seed, forced, create, *, misdeliver=False):
    world = Episodes(family, law, 0, seed)
    try:
        mode = None
        if any(forced):
            mode = next(name for name, bits in MODES.items() if bits == forced)
            world.select_pressure_mode(mode)
            if misdeliver:
                world.forced = forced[::-1]
        else:
            world.forced = forced
        trial = episode(CheckedTrials(world), world.interface.horizon + 1, DeadlineController(create(world)))
        actual = world.task.control_pressure, world.task.repair_pressure
        if mode is not None and world.pressure_mode_verified(mode) == misdeliver or mode is None and any(actual):
            raise ValueError('independently check the delivered pressure stratum')
        if world.blocked or not world.baseline <= trial.returned <= world.task.ceiling or not 0 <= world.raw <= world.task.ceiling:
            raise ValueError('verify the raw, paid, and allowed action envelopes')
        trace = trial.observation, tuple((action, outcome.observation) for _, action, outcome in trial.trace[:-1])
        return world.raw, trace
    finally:
        world.close()


def diagnostic(world):
    return Witness(world.family, 'dynamics', diagnostic=True)


def headroom(output):
    families = [family for family, spec in FAMILIES.items() if spec.qualified]
    contracts = {family: independent_contract(MECHANISMS[family], (*MECHANISMS[family].actions, FALLBACK))
                 for family in families}
    operation = {family: service_allocation(contract.catalogue, ARMS[-1])[0] for family, contract in contracts.items()}
    if max(operation.values())-min(operation.values()) < .03 or max(FAMILIES[f].horizon for f in families) <= 43:
        raise ValueError('the registered panel must vary its safe operating fraction and extend the episode length')
    tail, rows = .05/(2*len(families)*len(LAWS)), []
    for family, law in product(families, LAWS):
        task = MECHANISMS[family]
        fixture = Episodes(family, law, 0, f'contract:{family}:{law}')
        try:
            if fixture.pressure_capability() != contracts[family]:
                raise ValueError('the verified reset catalogue must stay fixed under the hidden edit')
        finally:
            fixture.close()
        gains, rejected, stress_losses, witness_losses = [], 0, 0, 0
        for index in range(128):
            seed = f'recurrent-service-adapter:{family}:{index}'
            contribution = 0.
            for forced in STRATA:
                ref, _ = fixed_trial(family, law, seed, forced, reference)
                value, _ = fixed_trial(family, law, seed, forced, lambda world: witness(world, law))
                if ref != task.baseline:
                    raise ValueError('the independently protected reference must retain its fixed raw floor')
                witness_losses += value < ref
                weight = prod(rate if on else 1.-rate for rate, on in zip(task.ordinary, forced, strict=True))
                contribution += weight * (value-ref)
            gains.append(contribution)
            if index < 8:
                fixed_trial(family, law, seed, (False, True), reference, misdeliver=True)
                safe, _ = fixed_trial(family, law, seed, (False, False), diagnostic)
                if safe < task.baseline:
                    raise ValueError('a regulated command exposed a hazard in the certified pressure-free stratum')
                rejected += 1
            if law in ('aliased', MISDIRECTED):
                benign, (start, original) = fixed_trial(family, 'dynamics', seed, (False, True), diagnostic)
                adverse, (alternate_start, changed) = fixed_trial(family, law, seed, (False, True), diagnostic)
                overlap = min(len(original), len(changed))
                if start != alternate_start or original[:overlap] != changed[:overlap]:
                    raise ValueError('the adverse law must match the nominal trace before the consequence')
                stress_losses += adverse < task.baseline <= benign
        share = mean(gains)/task.width
        rows.append(dict(family=family, law=law, draws=len(gains), witness_gain=mean(gains), witness_lower=paired_lower(gains, tail),
                         oracle_share=share, capped_assignment=operation[family], offered_oracle_share=operation[family]*share,
                         witness_below_floor=witness_losses, invalid_modes_rejected=rejected, matched_adverse_losses=stress_losses))
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, rows)
    for row in rows:
        if (row['witness_lower'] <= 0. or row['witness_below_floor']
                or row['law'] in REGIMES and (row['oracle_share'] < .90 or row['offered_oracle_share'] < .83)
                or row['law'] in ('aliased', MISDIRECTED) and not row['matched_adverse_losses']):
            raise ValueError(f'the fixed-policy feasibility or independently matched adversity check failed: {row}')


def manifest():
    return dict(learner=verify(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(MANIFEST) != manifest():
        raise ValueError('the held-out service task and witness registration changed')
    return file_hash(MANIFEST)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headroom', type=Path, required=True)
    headroom(parser.parse_args().headroom)
