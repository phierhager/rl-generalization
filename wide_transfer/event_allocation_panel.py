"""Register external families for the frozen trial-allocation comparison."""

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
from wide_transfer.event_allocation_evaluation import DRAWS, ENGINEERING, QUALIFICATION_SHARDS, REFUSAL_SHARDS, Evaluation
from wide_transfer.event_allocation_tasks import NativeShedding, SpinFeedback, TorsionalDrive
from wide_transfer.event_timed_repair import EVENT, compile_program, search_window
from wide_transfer.guarded_evaluation import ALIAS
from wide_transfer.panel import FALLBACK
from wide_transfer.repair_admission_panel import Episodes as ProtectedEpisodes
from wide_transfer.reset_role_evaluation import paired_lower
from wide_transfer.scope_monitor_evaluation import LAWS, MISDIRECTED
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.triggered_audit_panel import raw_return
from wide_transfer.verify import ROOT
from wide_transfer.verify_event_allocation import verify


NAMESPACE = 'external-event-trial-allocation'
MECHANISMS = dict(native_dou_dizhu=NativeShedding, torsional_drive=TorsionalDrive, spin_feedback=SpinFeedback,
                  spin_unprotected=SpinFeedback)
FAMILIES = {name: Family(task.horizon, task.baseline, name != 'spin_unprotected') for name, task in MECHANISMS.items()}
SHARDS = {name: QUALIFICATION_SHARDS if spec.qualified else REFUSAL_SHARDS for name, spec in FAMILIES.items()}
SOURCES = (
    '.github/workflows/wide-transfer-event-allocation-panel.yml',
    'WIDE_TRANSFER_EVENT_ALLOCATION_PANEL.md',
    'wide_transfer/event-allocation-headroom.csv',
    'wide_transfer/recourse-substitute-native-requirements.txt',
    'wide_transfer/event_allocation_panel.py',
    'wide_transfer/event_allocation_tasks.py',
    'wide_transfer/shared_event_tasks.py',
    'wide_transfer/scope_monitor_tasks.py',
    'wide_transfer/event_timed_tasks.py',
    'wide_transfer/repair_admission_panel.py',
)
MANIFEST = ROOT / 'wide_transfer' / 'event-allocation-panel-lock.json'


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


def event_witness(world, law):
    safe = DeadlineController(reference(world))
    if law in ('dynamics', ALIAS, MISDIRECTED):
        plan = scheduled(world)
        horizon = world.interface.horizon
        window = search_window((plan, None), horizon)
        return compile_program(safe, (plan, (EVENT, *window, 'enter', world.task.marker + 1)), horizon)
    common, rare = (SECURE, REVERSE) if law == 'objective' else (REVERSE, REVERSE) if law == 'actions' else (FAST, FAST)
    readings = ((1, rare), (2, common)) if law == 'observation' else ((1, common), (2, rare))
    return controller(safe, tuple((age, None, readings) for age in world.task.slots))


class FeedbackWitness:
    """Combine the fixed event policy with repeated public feedback decisions."""

    def __init__(self, base, law):
        self.base, self.law = base, law
        self.fallback, self.representation = base.fallback, self
        self.guards, self.table = {}, {}

    def start(self, observation):
        return self.base.representation.start(observation), observation

    def action(self, context, remaining, abort=False):
        base, observation = context
        if abort:
            return self.fallback
        if observation in SpinFeedback.feedback_tokens:
            positive = (observation == SpinFeedback.feedback_tokens[1]) != (self.law == 'observation')
            return (FAST if self.law == 'actions' else REVERSE) if positive else SECURE
        return self.base.action(base, remaining)

    def advance(self, context, action, observation):
        return self.base.representation.advance(context[0], action, observation), observation


def witness(world, law):
    fixed = event_witness(world, law)
    return FeedbackWitness(fixed, law) if isinstance(world.task, SpinFeedback) else fixed


def event_marker(family):
    return 'enter', MECHANISMS[family].marker + 1


def enforced_floor(family, _law):
    return FAMILIES[family].baseline if FAMILIES[family].qualified else None


def ceiling(family, _law):
    return MECHANISMS[family].ceiling


PANEL = Evaluation(NAMESPACE, FAMILIES, regimes, Episodes, reference, witness, enforced_floor, raw_return, ceiling,
                   event_marker=event_marker)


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
    rows, outside_schedule, verified_feedback = [], 0, False
    for family in families:
        task = MECHANISMS[family]
        ordinary, aligned = task.ordinary, task.aligned
        if not (ordinary[0] <= .015 and .001 <= ordinary[1] <= .003 and min(aligned) >= .40):
            raise ValueError(f'the two pressure directions leave their limits in {family}')
        floor = FAMILIES[family].baseline
        for law in regimes(family):
            moving = law in ('dynamics', ALIAS, MISDIRECTED)
            gains, fixed_gains, advantage, feedback, ages = [], [], [], [], set()
            for index in range(seeds):
                seed = f'event-allocation-adapter:{family}:{index}'
                gain = scheduled_gain = lift = feedback_gain = 0.
                for stratum in product((False, True), repeat=2):
                    def actual(policy, challenged=False):
                        return fixed_value(family, law, seed, policy, stratum, challenged)

                    weight = prod(prob if on else 1. - prob for prob, on in zip(ordinary, stratum, strict=True))
                    fixed_witness = lambda world: witness(world, law)
                    fixed_event = lambda world: event_witness(world, law)
                    before, _ = actual(reference)
                    after, age = actual(fixed_witness)
                    ages.add(age)
                    if min(before, after) < floor:
                        raise ValueError('the fixed reference or witness violated the raw floor')
                    gain += weight * (after - before)
                    if task is SpinFeedback:
                        feedback_gain += weight * (after - actual(fixed_event)[0])
                    if moving:
                        fixed = lambda world: controller(DeadlineController(reference(world)), scheduled(world))
                        nominal, _ = actual(fixed)
                        if nominal < floor or actual(fixed, True)[0] != nominal or actual(fixed_witness, True)[0] != after:
                            raise ValueError('the timing comparison is unsafe or changes within a matched pressure stratum')
                        scheduled_gain += weight * (nominal - before)
                        lift += weight * (actual(fixed_event)[0] - nominal)
                        for action, forced in zip((REVERSE, SECURE), stratum, strict=True):
                            control = lambda world: repeated_probe(world, action)
                            vulnerable, _ = actual(control)
                            if (vulnerable < floor) != forced or actual(control, True)[0] != vulnerable:
                                raise ValueError(f'the registered fault directions are not isolated in {family}/{law}')
                gains.append(gain)
                fixed_gains.append(scheduled_gain)
                advantage.append(lift)
                feedback.append(feedback_gain)
            probe = Episodes(family, law, 0, f'event-allocation-pressure:{family}')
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
            if law == 'dynamics' and task is SpinFeedback and mean(feedback) >= .025:
                verified_feedback = True
            rows.append(dict(family=family, regime=law, draws=seeds, ceiling=task.ceiling, witness_gain=mean(gains),
                             witness_lower=gain_lower, scheduled_gain=mean(fixed_gains) if moving else None,
                             event_lift=mean(advantage) if moving else None,
                             event_lift_lower=paired_lower(advantage, tail) if moving else None,
                             repeated_feedback_gain=mean(feedback) if task is SpinFeedback else None,
                             earliest_decision=min(ages), latest_decision=max(ages),
                             ordinary_control_risk=ordinary[0], ordinary_repair_risk=ordinary[1],
                             challenge_control_risk=challenged[0], challenge_repair_risk=challenged[1],
                             isolated_faults=moving))
    if outside_schedule < 2:
        raise ValueError('two dynamic families must have independent verified timing headroom')
    if not verified_feedback:
        raise ValueError('repeated public feedback must add feasible gain on the spin family')
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, rows)


def manifest():
    return dict(learner=verify(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(MANIFEST) != manifest():
        raise ValueError('the event allocation panel changed after registration')
    return file_hash(MANIFEST)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headroom', type=Path, required=True)
    args = parser.parse_args()
    headroom(args.headroom)
