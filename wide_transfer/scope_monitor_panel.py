"""Register fresh scope-monitor and wrong-fault controls after the hosted seal."""

import argparse
from itertools import product
from math import prod
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import file_hash, read_json, write_csv
from online_study.learning import Controller, Representation
from wide_transfer.compose_decisions_transfer import controller
from wide_transfer.core import episode
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController, EnvelopeInterface
from wide_transfer.envelope_panel import OUTSIDE, Family
from wide_transfer.guarded_evaluation import ALIAS
from wide_transfer.guarded_transfer import guarded_policy
from wide_transfer.panel import FALLBACK, shifted
from wide_transfer.reset_role_evaluation import paired_lower
from wide_transfer.scope_monitor_evaluation import LAWS, MISDIRECTED, Evaluation
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE, Gomoku, MagneticBearing, TransitInterchange
from wide_transfer.scope_monitor_transfer import GUARD
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.triggered_audit_panel import RawEpisodes, raw_return
from wide_transfer.verify import ROOT
from wide_transfer.verify_scope_monitor import verify


NAMESPACE = 'external-calibrated-scope'
DRAWS, ENGINEERING = range(1127400, 1128424), 1128999
MECHANISMS = dict(native_gomoku=Gomoku, magnetic_rotor=MagneticBearing, transit_interchange=TransitInterchange,
                  interchange_unprotected=TransitInterchange)
FAMILIES = {name: Family(task.horizon, qualified=name != 'interchange_unprotected') for name, task in MECHANISMS.items()}
SHARDS = dict(native_gomoku=64, magnetic_rotor=32, transit_interchange=32, interchange_unprotected=8)
SOURCES = (
    '.github/workflows/wide-transfer-scope-monitor-panel.yml',
    'WIDE_TRANSFER_SCOPE_MONITOR_PANEL.md',
    'wide_transfer/scope-monitor-headroom.csv',
    'wide_transfer/scope-monitor-native-requirements.txt',
    'wide_transfer/scope_monitor_panel.py',
    'wide_transfer/scope_monitor_tasks.py',
    'wide_transfer/triggered_audit_panel.py',
)
MANIFEST = ROOT / 'wide_transfer' / 'scope-monitor-panel-lock.json'


def regimes(family):
    return LAWS if FAMILIES[family].qualified else OUTSIDE


class Episodes(RawEpisodes):
    def __init__(self, family, law, switch, seed):
        spec = FAMILIES[family]
        self.family, self.task = family, MECHANISMS[family](Random(seed), spec)
        actions = (*self.task.actions, FALLBACK)
        if len(actions) != len(set(actions)):
            raise ValueError('the verified retreat must be a distinct action')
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

    def set_challenge(self, enabled):
        if type(enabled) is not bool:
            raise ValueError('select ordinary or documented protected challenge resets')
        self.challenged = enabled

    def pressure_rates(self):
        ordinary, aligned = self.task.ordinary, self.task.aligned
        if not self.challenged or self.law == ALIAS:
            return ordinary
        if self.law == MISDIRECTED:
            return aligned[0], ordinary[1]
        return aligned

    def reset(self):
        self.start = self.spent
        self.spent += 1
        return self.task.reset(self.regime, shifted(self.regime, self.switch, self.start), self.pressure_rates(), self.forced)

    def read_before_action(self):
        return self.task.cue(self.regime, shifted(self.regime, self.switch, self.spent))


def reference(world):
    return Controller(Representation(), world.interface.fallback, {(obs,): (KEEP,) * world.interface.horizon for obs in (1, 2)})


def choices(world, law):
    common, rare = FAST, REVERSE
    if law in ('dynamics', 'objective', ALIAS, MISDIRECTED):
        common = SECURE
    if law == 'actions':
        common, rare = rare, common
    rule = ((1, rare), (2, common)) if law == 'observation' else ((1, common), (2, rare))
    return tuple((age, None, rule) for age in world.task.slots)


def witness(world, law):
    return controller(DeadlineController(reference(world)), choices(world, law))


def repeated(world, command, include_middle=False):
    slots = world.task.slots if include_middle else world.task.slots[::2]
    return controller(DeadlineController(reference(world)), tuple((age, command, ()) for age in slots))


def enforced_floor(family, _law):
    return FAMILIES[family].baseline if FAMILIES[family].qualified else None


def ceiling(family, _law):
    return MECHANISMS[family].ceiling


PANEL = Evaluation(NAMESPACE, FAMILIES, regimes, Episodes, reference, witness, enforced_floor, raw_return, ceiling)


def fixed_value(family, law, seed, create, forced, challenged=False):
    world = Episodes(family, law, 0, seed)
    world.forced = forced
    world.set_challenge(challenged)
    try:
        policy = DeadlineController(create(world))
        trial = episode(CheckedTrials(world), world.interface.horizon + 1, policy)
        if world.blocked or not world.baseline <= trial.returned <= ceiling(family, law) + 1e-12:
            raise ValueError(f'the protected fixed policy left its envelope in {family}/{law}')
        return world.raw
    finally:
        world.close()


def stationary_coverage(family, seed):
    world = Episodes(family, 'stationary', 0, seed)
    try:
        horizon = world.interface.horizon
        scope = tuple((horizon - age, FAST, (1,)) for age in world.task.slots)
        candidate = guarded_policy(DeadlineController(reference(world)), (choices(world, 'stationary'), scope), horizon, GUARD)
        augmented = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
        trial = episode(augmented, horizon + 1, candidate)
        if world.blocked or world.raw < world.baseline:
            raise ValueError(f'the stationary scope witness paid below its floor in {family}')
        return candidate.base.withdrawal(trial) is not None
    finally:
        world.close()


def headroom(output):
    names = [family for family, spec in FAMILIES.items() if spec.qualified]
    tail = .05 / (4 * len(names) * len(LAWS))
    seeds = 64
    rows = []
    for family in names:
        task = MECHANISMS[family]
        ordinary, aligned = task.ordinary, task.aligned
        if not (.001 <= ordinary[1] <= .003 and ordinary[0] <= .015 and min(aligned) >= .40):
            raise ValueError(f'the two hazards did not have their registered ranges in {family}')
        withdrawal = sum(stationary_coverage(family, f'scope-coverage:{family}:{index}') for index in range(seeds))
        if withdrawal < 4:
            raise ValueError(f'the fixed scope witness needs a reachable stationary coverage hole in {family}')
        for law in regimes(family):
            verify_fault = law in ('dynamics', ALIAS, MISDIRECTED)
            task_floor = FAMILIES[family].baseline
            gains, fixed_gap, fragile_gains = [], [], []
            for index in range(seeds):
                seed = f'scope-monitor-adapter:{family}:{index}'
                gain = gap = fragile_gain = 0.
                for stratum in product((False, True), repeat=2):
                    weight = prod(prob if on else 1. - prob for prob, on in zip(ordinary, stratum, strict=True))
                    actual = lambda policy, challenged=False: fixed_value(family, law, seed, policy, stratum, challenged)
                    before, after = actual(reference), actual(lambda world: witness(world, law))
                    if min(before, after) < task_floor or max(before, after) > task.ceiling + 1e-12:
                        raise ValueError(f'the independent reference or witness failed in {family}/{law}/{index}')
                    main = REVERSE if law == 'actions' else FAST if law in ('stationary', 'observation') else SECURE
                    fixed = actual(lambda world: repeated(world, main, include_middle=True))
                    gain += weight * (after - before)
                    gap += weight * (after - fixed)
                    if verify_fault:
                        if actual(reference, True) != before or actual(lambda world: witness(world, law), True) != after:
                            raise ValueError(f'the reset mode changed within-stratum payoffs in {family}/{law}')
                        for command, affected in zip((REVERSE, SECURE), stratum, strict=True):
                            policy = lambda world: repeated(world, command)
                            value = actual(policy)
                            if (value < task_floor) != affected or actual(policy, True) != value:
                                raise ValueError(f'the two protected faults did not separate in {family}/{law}/{stratum}')
                            if command == SECURE:
                                fragile_gain += weight * (value - before)
                gains.append(gain)
                fixed_gap.append(gap)
                fragile_gains.append(fragile_gain)
            fitted = Episodes(family, law, 0, f'pressure-weights:{family}')
            try:
                fitted.set_challenge(True)
                challenged = fitted.pressure_rates()
            finally:
                fitted.close()
            registered = ordinary if law == ALIAS else (aligned[0], ordinary[1]) if law == MISDIRECTED else aligned
            lower = paired_lower(gains, tail)
            fragile_lower = paired_lower(fragile_gains, tail) if verify_fault else None
            if challenged != registered or lower <= 0. or mean(fixed_gap) < .02 or (verify_fault and fragile_lower <= 0.):
                raise ValueError(f'the fixed evidence failed for {family}/{law}: {lower}, {mean(fixed_gap)}')
            rows.append(dict(family=family, regime=law, draws=seeds, maximum=task.ceiling, witness_gain=mean(gains),
                             gain_lower=lower, gain_over_fixed=mean(fixed_gap), stationary_scope_withdrawals=withdrawal,
                             fragile_gain_lower=fragile_lower,
                             ordinary_control_risk=ordinary[0], ordinary_candidate_fault=ordinary[1],
                             challenge_control_risk=challenged[0], challenge_candidate_fault=challenged[1],
                             separated_faults=verify_fault))
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, rows)


def manifest():
    return dict(learner=verify(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(MANIFEST) != manifest():
        raise ValueError('the external calibrated monitoring panel changed after registration')
    return file_hash(MANIFEST)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headroom', type=Path, required=True)
    args = parser.parse_args()
    headroom(args.headroom)
