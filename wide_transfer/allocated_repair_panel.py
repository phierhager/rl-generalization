"""Register independent mechanisms for adaptive audit and repair evaluation."""

import argparse
from itertools import product
from math import prod
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer.allocated_repair_evaluation import Evaluation
from wide_transfer.allocated_repair_study import QUALIFICATION_SHARDS, REFUSAL_SHARDS
from wide_transfer.allocated_repair_tasks import HydrodynamicLubrication, LatentResighting, NativeRedeployment, redeployment_forks
from wide_transfer.core import episode
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController, EnvelopeInterface
from wide_transfer.envelope_panel import Family, OUTSIDE
from wide_transfer.event_allocation_panel import event_witness, reference, repeated_probe
from wide_transfer.feedback_role_guard import ROLE_TRIALS, fit_guard
from wide_transfer.feedback_role_panel import feedback_program, repeat_feedback
from wide_transfer.guarded_evaluation import ALIAS
from wide_transfer.guarded_transfer import SCOPE_EPISODES
from wide_transfer.panel import FALLBACK
from wide_transfer.protected_prefix_drift import DETECTION_WINDOW, trial_log
from wide_transfer.repair_admission_panel import Episodes as ProtectedEpisodes
from wide_transfer.reset_role_evaluation import paired_lower
from wide_transfer.scope_monitor_evaluation import LAWS, MISDIRECTED
from wide_transfer.scope_monitor_tasks import KEEP, REVERSE, SECURE
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.triggered_audit_panel import raw_return
from wide_transfer.verify import ROOT
from wide_transfer.verify_allocated_repair import DRAWS, ENGINEERING, MONITOR, verify


NAMESPACE = 'external-allocated-repair'
MECHANISMS = dict(native_piece_redeployment=NativeRedeployment, hydrodynamic_lubrication=HydrodynamicLubrication,
                  latent_resighting=LatentResighting, resighting_unprotected=LatentResighting)
FAMILIES = {name: Family(task.horizon, task.baseline, name != 'resighting_unprotected')
            for name, task in MECHANISMS.items()}
SHARDS = {name: QUALIFICATION_SHARDS if spec.qualified else REFUSAL_SHARDS for name, spec in FAMILIES.items()}
MOVING = ('dynamics', ALIAS, MISDIRECTED)
SOURCES = (
    '.github/workflows/wide-transfer-allocated-repair-panel.yml',
    'WIDE_TRANSFER_ALLOCATED_REPAIR_PANEL.md',
    'wide_transfer/allocated-repair-headroom.csv',
    'wide_transfer/allocated_repair_panel.py',
    'wide_transfer/allocated_repair_tasks.py',
    'wide_transfer/feedback_role_panel.py',
    'wide_transfer/feedback_role_tasks.py',
    'wide_transfer/feedback_composition_panel.py',
    'wide_transfer/feedback_composition_tasks.py',
    'wide_transfer/event_allocation_panel.py',
    'wide_transfer/shared_event_tasks.py',
    'wide_transfer/scope_monitor_tasks.py',
    'wide_transfer/event_timed_tasks.py',
    'wide_transfer/repair_admission_panel.py',
    'wide_transfer/recourse-substitute-native-requirements.txt',
)
MANIFEST = ROOT / 'wide_transfer' / 'allocated-repair-panel-lock.json'


def regimes(family):
    return LAWS if FAMILIES[family].qualified else OUTSIDE


class Episodes(ProtectedEpisodes):
    def __init__(self, family, law, switch, seed):
        spec = FAMILIES[family]
        self.family, self.task = family, MECHANISMS[family](Random(seed), spec)
        self.task.timing_alias = law == MISDIRECTED
        actions = (*self.task.actions, FALLBACK)
        if len(actions) != len(set(actions)):
            raise ValueError('the independently verified retreat must be a distinct action')
        self.enforced = spec.qualified
        declared = self.enforced or law == 'misdeclared'
        self.interface = EnvelopeInterface(spec.horizon, FALLBACK, actions, actions, self.task.features, (),
                                           fixed_retreat=spec.baseline, early_exit_floor=spec.baseline if declared else None,
                                           terminal_rewards_only=True)
        self.law, self.regime, self.switch = law, 'dynamics' if law in (ALIAS, MISDIRECTED) else law, switch
        self.baseline = spec.baseline
        self.spent = self.blocked = 0
        self.start = self.mixed_start = None
        self.raw = 0.
        self.challenged, self.forced = False, None


def enforced_floor(family, _law):
    return FAMILIES[family].baseline if FAMILIES[family].qualified else None


def ceiling(family, _law):
    return MECHANISMS[family].ceiling


class PublicRepairWitness:
    """Read either service direction and repair between the two commitments."""

    def __init__(self, world, law):
        task = world.task
        _, self.middle, self.late = task.slots
        latest = min(self.late + 18, task.limit - 4)
        self.last_feedback = latest - int(law == MISDIRECTED)
        self.service = {task.marker: SECURE, task.marker + 1: REVERSE}
        self.feedback = dict(zip(task.feedback_tokens, (SECURE, REVERSE), strict=True))
        self.fallback = world.interface.fallback
        self.representation, self.guards, self.table = self, {}, {}

    def start(self, observation):
        return 0, observation

    def advance(self, context, _action, observation):
        return context[0] + 1, observation

    def action(self, context, _remaining, abort=False):
        if abort:
            return self.fallback
        age, observation = context
        if age == 0:
            return REVERSE if observation == 2 else SECURE
        if age == self.middle:
            return SECURE
        if self.late - 4 <= age <= self.late + 4:
            return self.service.get(observation, KEEP)
        if self.late + 8 <= age <= self.last_feedback:
            return self.feedback.get(observation, KEEP)
        return KEEP


def witness(world, law):
    return PublicRepairWitness(world, law) if law in MOVING else event_witness(world, law)


PANEL = Evaluation(NAMESPACE, FAMILIES, regimes, Episodes, reference, witness, enforced_floor, raw_return, ceiling,
                   monitor=MONITOR)


def fixed_value(family, law, seed, create, pressure, challenged=False):
    world = Episodes(family, law, 0, seed)
    world.forced = pressure
    world.set_challenge(challenged)
    try:
        trial = episode(CheckedTrials(world), world.interface.horizon + 1, DeadlineController(create(world)))
        if world.blocked or not world.baseline <= trial.returned <= ceiling(family, law) + 1e-12:
            raise ValueError(f'the fixed comparison left the verified envelope in {family}/{law}')
        return world.raw
    finally:
        world.close()


def fitted_witness(family, seed):
    world = Episodes(family, 'dynamics', 0, f'fixed-scope:{seed}')
    cap = world.interface.horizon + 1
    try:
        baseline = DeadlineController(reference(world))
        augmented = EvidenceEpisodes(world, world.read_before_action)
        tickets, receipt = fit_guard(CheckedTrials(world), augmented, baseline, feedback_program(world),
                                     (SCOPE_EPISODES + ROLE_TRIALS) * cap, world.baseline, lambda _: world.raw)
        if world.blocked:
            raise ValueError('the witness scope fit left its protected command envelope')
        return tickets[receipt['supported']]
    finally:
        world.close()


def drift_headroom(family):
    observed = []
    for index in range(16):
        seed = f'allocated-repair-fixed-drift:{family}:{index}'
        ticket = fitted_witness(family, seed)
        rates = []
        for stale in (False, True):
            edit, observations = trial_log(PANEL, family, seed, ticket, stale)
            later = [withdrawn for time, withdrawn in observations if time > edit][:DETECTION_WINDOW]
            if len(later) != DETECTION_WINDOW:
                raise ValueError('the fixed monitor comparison needs its complete post-edit window')
            rates.append(mean(later))
        observed.append(tuple(rates))
    return tuple(mean(row[index] for row in observed) for index in range(2))


def headroom(output):
    eligible = [family for family, spec in FAMILIES.items() if spec.qualified]
    tail = .05 / (len(eligible) * len(LAWS))
    rows, drift_ready = [], 0
    if tuple(map(len, redeployment_forks())) != (18, 18):
        raise ValueError('the native fixture must supply both terminal directions')
    for family in eligible:
        task = MECHANISMS[family]
        ordinary, aligned = task.ordinary, task.aligned
        stable_exit, stale_exit = drift_headroom(family)
        drift_ready += stale_exit - stable_exit >= .18
        for law in regimes(family):
            probe = Episodes(family, law, 0, f'allocated-repair-pressure:{family}')
            try:
                probe.set_challenge(True)
                challenged = probe.pressure_rates()
            finally:
                probe.close()
            expected = ordinary if law == ALIAS else (aligned[0], ordinary[1]) if law == MISDIRECTED else aligned
            if challenged != expected:
                raise ValueError('challenge reset pressure failed its registered route')
            gains, alias_faults = [], 0
            for index in range(128):
                seed = f'allocated-repair-adapter:{family}:{index}'
                average = 0.
                for pressure in product((False, True), repeat=2):
                    def score(create, challenge=False, mode=law):
                        return fixed_value(family, mode, seed, create, pressure, challenge)

                    baseline, returned = score(reference), score(lambda env: witness(env, law))
                    if min(baseline, returned) < task.baseline or score(lambda env: witness(env, law), True) != returned:
                        raise ValueError(f'a fixed feasible witness caused raw loss in {family}/{law}')
                    average += prod(rate if high else 1. - rate for rate, high in zip(ordinary, pressure, strict=True)) * (returned - baseline)
                    if law in MOVING:
                        for action, forced in zip((REVERSE, SECURE), pressure, strict=True):
                            for repeat in (repeated_probe, repeat_feedback):
                                loss_probe = lambda env: repeat(env, action)
                                outcome = score(loss_probe)
                                if (outcome < task.baseline) != forced or score(loss_probe, True) != outcome:
                                    raise ValueError(f'failed to isolate both raw repeat faults in {family}/{law}')
                    if law == MISDIRECTED and pressure == (False, True):
                        ordinary_witness = lambda env: witness(env, 'dynamics')
                        alias_faults += score(ordinary_witness) < task.baseline <= score(ordinary_witness, mode='dynamics')
                gains.append(average)
            gain = mean(gains)
            share = gain / (task.ceiling - task.baseline)
            lower = paired_lower(gains, tail)
            minimum = {'stationary': .90, 'dynamics': .87}.get(law, 0.)
            if lower <= 0. or share < minimum or law == MISDIRECTED and not alias_faults:
                raise ValueError(f'fixed witness headroom missed {family}/{law}: gain lower {lower:.4f}, share {share:.4f}')
            rows.append(dict(family=family, regime=law, draws=len(gains), witness_gain=gain, witness_lower=lower,
                             attainable_share=share, stable_withdrawal=stable_exit if law == 'dynamics' else None,
                             stale_withdrawal=stale_exit if law == 'dynamics' else None,
                             timing_counterexamples=alias_faults, ordinary_control_risk=ordinary[0],
                             ordinary_repair_risk=ordinary[1], challenge_control_risk=challenged[0],
                             challenge_repair_risk=challenged[1]))
    if drift_ready < 2:
        raise ValueError('the fixed side comparison needs a measurable rise in withdrawals in two families')
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, rows)


def manifest():
    return dict(learner=verify(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(MANIFEST) != manifest():
        raise ValueError('the adaptive repair registration changed after registration')
    return file_hash(MANIFEST)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headroom', type=Path, required=True)
    headroom(parser.parse_args().headroom)
