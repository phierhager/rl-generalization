"""Register held-out mechanisms for shared counterfactual event evidence."""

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
from wide_transfer.envelope_learner import DeadlineController, EnvelopeInterface
from wide_transfer.envelope_panel import Family, OUTSIDE
from wide_transfer.shared_event_evaluation import Evaluation
from wide_transfer.event_timed_repair import EVENT, compile_program, search_window
from wide_transfer.shared_event_tasks import NativeCrowd, SceneHandoff, ShearMixing
from wide_transfer.guarded_evaluation import ALIAS
from wide_transfer.panel import FALLBACK
from wide_transfer.repair_admission_panel import Episodes as ProtectedEpisodes
from wide_transfer.reset_role_evaluation import paired_lower
from wide_transfer.scope_monitor_evaluation import LAWS, MISDIRECTED
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.triggered_audit_panel import raw_return
from wide_transfer.verify import ROOT
from wide_transfer.verify_shared_event import verify


NAMESPACE = 'external-shared-event-log'
DRAWS, ENGINEERING = range(1140800, 1141824), 1142199
MECHANISMS = dict(native_crowd_2d=NativeCrowd, shear_mixing=ShearMixing, scene_handoff=SceneHandoff,
                  scene_unprotected=SceneHandoff)
FAMILIES = {name: Family(task.horizon, task.baseline, name != 'scene_unprotected') for name, task in MECHANISMS.items()}
SHARDS = dict(native_crowd_2d=32, shear_mixing=32, scene_handoff=32, scene_unprotected=8)
SOURCES = (
    '.github/workflows/wide-transfer-shared-event-panel.yml',
    'WIDE_TRANSFER_SHARED_EVENT_PANEL.md',
    'wide_transfer/shared-event-headroom.csv',
    'wide_transfer/recourse-substitute-native-requirements.txt',
    'wide_transfer/shared_event_panel.py',
    'wide_transfer/shared_event_tasks.py',
    'wide_transfer/event_timed_tasks.py',
    'wide_transfer/repair_admission_panel.py',
)
MANIFEST = ROOT / 'wide_transfer' / 'shared-event-panel-lock.json'


def regimes(family):
    return LAWS if FAMILIES[family].qualified else OUTSIDE


class Episodes(ProtectedEpisodes):
    def __init__(self, family, law, switch, seed):
        spec = FAMILIES[family]
        self.family, self.task = family, MECHANISMS[family](Random(seed), spec)
        actions = (*self.task.actions, FALLBACK)
        if len(actions) != len(set(actions)):
            raise ValueError('the verified retreat overlaps an available command')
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


def reference(world):
    hold = (KEEP,) * world.interface.horizon
    return Controller(Representation(), world.interface.fallback, {(token,): hold for token in range(1, 13)})


def scheduled(world):
    first, last = world.task.slots[::2]
    return (first, SECURE, ()), (last, REVERSE, ())


def repeated_probe(world, command):
    plan = tuple((age, command, ()) for age in world.task.slots[::2])
    return controller(DeadlineController(reference(world)), plan)


def witness(world, law):
    safe = DeadlineController(reference(world))
    if law in ('dynamics', ALIAS, MISDIRECTED):
        plan = scheduled(world)
        horizon = world.interface.horizon
        window = search_window((plan, None), horizon)
        return compile_program(safe, (plan, (EVENT, *window, 'enter', world.task.marker + 1)), horizon)
    common, rare = (SECURE, REVERSE) if law == 'objective' else (REVERSE, REVERSE) if law == 'actions' else (FAST, FAST)
    readings = ((1, rare), (2, common)) if law == 'observation' else ((1, common), (2, rare))
    return controller(safe, tuple((age, None, readings) for age in world.task.slots))


def enforced_floor(family, _law):
    return FAMILIES[family].baseline if FAMILIES[family].qualified else None


def ceiling(family, _law):
    return MECHANISMS[family].ceiling


PANEL = Evaluation(NAMESPACE, FAMILIES, regimes, Episodes, reference, witness, enforced_floor, raw_return, ceiling)


def fixed_value(family, law, seed, create, pressure, challenged=False):
    world = Episodes(family, law, 0, seed)
    world.forced = pressure
    world.set_challenge(challenged)
    try:
        trial = episode(CheckedTrials(world), world.interface.horizon + 1, DeadlineController(create(world)))
        if world.blocked or not world.baseline <= trial.returned <= ceiling(family, law) + 1e-12:
            raise ValueError(f'a fixed comparison left the verified payout envelope in {family}/{law}')
        index = world.task.arrival if world.regime == 'dynamics' else world.task.slots[-1]
        return world.raw, index
    finally:
        world.close()


def headroom(output):
    families = [family for family, spec in FAMILIES.items() if spec.qualified]
    tail = .05 / (3 * len(families) * len(LAWS))
    seeds = 128
    rows, outside_schedule = [], 0
    for family in families:
        task = MECHANISMS[family]
        ordinary, aligned = task.ordinary, task.aligned
        if not (ordinary[0] <= .015 and .001 <= ordinary[1] <= .003 and min(aligned) >= .40):
            raise ValueError(f'the two pressure directions leave their limits in {family}')
        floor = FAMILIES[family].baseline
        for law in regimes(family):
            moving = law in ('dynamics', ALIAS, MISDIRECTED)
            gains, fixed_gains, advantage, ages = [], [], [], set()
            for index in range(seeds):
                seed = f'shared-event-adapter:{family}:{index}'
                gain = scheduled_gain = lift = 0.
                for stratum in product((False, True), repeat=2):
                    def actual(policy, challenged=False):
                        return fixed_value(family, law, seed, policy, stratum, challenged)

                    weight = prod(prob if on else 1. - prob for prob, on in zip(ordinary, stratum, strict=True))
                    fixed_witness = lambda world: witness(world, law)
                    before, _ = actual(reference)
                    after, age = actual(fixed_witness)
                    ages.add(age)
                    if min(before, after) < floor:
                        raise ValueError('the fixed reference or witness violated the raw floor')
                    gain += weight * (after - before)
                    if moving:
                        fixed = lambda world: controller(DeadlineController(reference(world)), scheduled(world))
                        nominal, _ = actual(fixed)
                        if nominal < floor or actual(fixed, True)[0] != nominal or actual(fixed_witness, True)[0] != after:
                            raise ValueError('the timing comparison is unsafe or changes within a matched pressure stratum')
                        scheduled_gain += weight * (nominal - before)
                        lift += weight * (after - nominal)
                        for action, forced in zip((REVERSE, SECURE), stratum, strict=True):
                            control = lambda world: repeated_probe(world, action)
                            vulnerable, _ = actual(control)
                            if (vulnerable < floor) != forced or actual(control, True)[0] != vulnerable:
                                raise ValueError(f'the registered fault directions are not isolated in {family}/{law}')
                gains.append(gain)
                fixed_gains.append(scheduled_gain)
                advantage.append(lift)
            probe = Episodes(family, law, 0, f'shared-event-pressure:{family}')
            try:
                probe.set_challenge(True)
                challenged = probe.pressure_rates()
            finally:
                probe.close()
            expected = ordinary if law == ALIAS else (aligned[0], ordinary[1]) if law == MISDIRECTED else aligned
            gain_lower = paired_lower(gains, tail)
            if gain_lower <= 0. or challenged != expected:
                raise ValueError(f'the fixed witness failed in {family}/{law}')
            if law == 'dynamics' and len(ages) >= 2 and mean(advantage) >= .12 and paired_lower(fixed_gains, tail) > 0.:
                outside_schedule += 1
            rows.append(dict(family=family, regime=law, draws=seeds, ceiling=task.ceiling, witness_gain=mean(gains),
                             witness_lower=gain_lower, scheduled_gain=mean(fixed_gains) if moving else None,
                             event_lift=mean(advantage) if moving else None,
                             event_lift_lower=paired_lower(advantage, tail) if moving else None,
                             earliest_decision=min(ages), latest_decision=max(ages),
                             ordinary_control_risk=ordinary[0], ordinary_repair_risk=ordinary[1],
                             challenge_control_risk=challenged[0], challenge_repair_risk=challenged[1],
                             isolated_faults=moving))
    if outside_schedule < 2:
        raise ValueError('two dynamic families must have independent verified timing headroom')
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, rows)


def manifest():
    return dict(learner=verify(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(MANIFEST) != manifest():
        raise ValueError('the shared event panel changed after registration')
    return file_hash(MANIFEST)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headroom', type=Path, required=True)
    args = parser.parse_args()
    headroom(args.headroom)
