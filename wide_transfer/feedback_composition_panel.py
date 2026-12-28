"""Register new mechanisms and independent fixed witnesses for feedback composition."""

import argparse
from itertools import product
from math import prod
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer.core import episode
from wide_transfer.envelope_learner import DeadlineController, EnvelopeInterface
from wide_transfer.envelope_panel import Family, OUTSIDE
from wide_transfer.event_allocation_panel import event_witness, reference, repeated_probe
from wide_transfer.feedback_composition_evaluation import (
    DRAWS, ENGINEERING, QUALIFICATION_SHARDS, REFUSAL_SHARDS, Evaluation,
)
from wide_transfer.feedback_composition_tasks import BondPercolation, KiteTrim, NativeReconnaissance
from wide_transfer.guarded_evaluation import ALIAS
from wide_transfer.panel import FALLBACK
from wide_transfer.repair_admission_panel import Episodes as ProtectedEpisodes
from wide_transfer.reset_role_evaluation import paired_lower
from wide_transfer.scope_monitor_evaluation import LAWS, MISDIRECTED
from wide_transfer.scope_monitor_tasks import FAST, REVERSE, SECURE
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.triggered_audit_panel import raw_return
from wide_transfer.verify import ROOT
from wide_transfer.verify_feedback_composition import verify


NAMESPACE = 'external-composed-feedback'
MECHANISMS = dict(native_reconnaissance=NativeReconnaissance, kite_trim=KiteTrim,
                  bond_percolation=BondPercolation, percolation_unprotected=BondPercolation)
FAMILIES = {name: Family(task.horizon, task.baseline, name != 'percolation_unprotected')
            for name, task in MECHANISMS.items()}
SHARDS = {name: QUALIFICATION_SHARDS if spec.qualified else REFUSAL_SHARDS for name, spec in FAMILIES.items()}
SOURCES = (
    '.github/workflows/wide-transfer-feedback-composition-panel.yml',
    'WIDE_TRANSFER_FEEDBACK_COMPOSITION_PANEL.md',
    'wide_transfer/feedback-composition-headroom.csv',
    'wide_transfer/recourse-substitute-native-requirements.txt',
    'wide_transfer/feedback_composition_panel.py',
    'wide_transfer/feedback_composition_tasks.py',
    'wide_transfer/event_allocation_panel.py',
    'wide_transfer/shared_event_tasks.py',
    'wide_transfer/scope_monitor_tasks.py',
    'wide_transfer/event_timed_tasks.py',
    'wide_transfer/repair_admission_panel.py',
)
MANIFEST = ROOT / 'wide_transfer' / 'feedback-composition-panel-lock.json'
MOVING = ('dynamics', ALIAS, MISDIRECTED)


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


class FeedbackWitness:
    """Follow the fixed predecessor except on the selected feedback readings."""

    def __init__(self, base, commands):
        self.base, self.commands = base, commands
        self.fallback, self.representation = base.fallback, self
        self.guards, self.table = {}, {}

    def start(self, observation):
        return self.base.representation.start(observation), observation

    def action(self, context, remaining, abort=False):
        if abort:
            return self.fallback
        base, observation = context
        if observation in self.commands:
            return self.commands[observation]
        return self.base.action(base, remaining)

    def advance(self, context, action, observation):
        return self.base.representation.advance(context[0], action, observation), observation


def witness(world, law, selected=(0, 1), repeated=None):
    tokens = world.task.feedback_tokens[::(-1 if law == 'observation' else 1)]
    commands = (SECURE, FAST if law == 'actions' else REVERSE)
    response = {tokens[index]: commands[index] if repeated is None else repeated for index in selected}
    return FeedbackWitness(event_witness(world, law), response)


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
        return world.raw, world.task.arrival, world.task.feedback_times
    finally:
        world.close()


def headroom(output):
    families = [family for family, spec in FAMILIES.items() if spec.qualified]
    tail = .05 / (2 * len(families) * len(LAWS))
    seeds = 128
    rows, feedback_families = [], 0
    for family in families:
        task = MECHANISMS[family]
        ordinary, aligned = task.ordinary, task.aligned
        if not (0. < ordinary[0] <= .015 and .001 <= ordinary[1] <= .003 and min(aligned) >= .40):
            raise ValueError(f'the two pressure directions leave their limits in {family}')
        for law in regimes(family):
            moving = law in MOVING
            gains, single_gains, extra, base_ages, first_cues, last_cues = [], [], [], set(), set(), set()
            for index in range(seeds):
                seed = f'feedback-composition-adapter:{family}:{index}'
                gain = single_gain = incremental = 0.
                for stratum in product((False, True), repeat=2):
                    def actual(policy, challenged=False):
                        return fixed_value(family, law, seed, policy, stratum, challenged)

                    weight = prod(prob if on else 1. - prob for prob, on in zip(ordinary, stratum, strict=True))
                    fixed = lambda world: witness(world, law)
                    before, _, _ = actual(reference)
                    after, base_age, (first, last) = actual(fixed)
                    single = max(actual(lambda world: witness(world, law, (0,)))[0],
                                 actual(lambda world: witness(world, law, (1,)))[0])
                    if min(before, after, single) < task.baseline or actual(fixed, True)[0] != after:
                        raise ValueError(f'the fixed reference or witness violated raw protection in {family}/{law}')
                    base_ages.add(base_age)
                    first_cues.add(first)
                    last_cues.add(last)
                    gain += weight * (after - before)
                    single_gain += weight * (single - before)
                    incremental += weight * (after - single)
                    if moving:
                        for action, forced in zip((REVERSE, SECURE), stratum, strict=True):
                            fixed_repeat = lambda world: repeated_probe(world, action)
                            feedback_repeat = lambda world: witness(world, law, repeated=action)
                            for control in (fixed_repeat, feedback_repeat):
                                vulnerable, _, _ = actual(control)
                                if (vulnerable < task.baseline) != forced or actual(control, True)[0] != vulnerable:
                                    raise ValueError(f'the registered fault directions are not isolated in {family}/{law}')
                gains.append(gain)
                single_gains.append(single_gain)
                extra.append(incremental)
            probe = Episodes(family, law, 0, f'feedback-composition-pressure:{family}')
            try:
                probe.set_challenge(True)
                challenged = probe.pressure_rates()
            finally:
                probe.close()
            expected = ordinary if law == ALIAS else (aligned[0], ordinary[1]) if law == MISDIRECTED else aligned
            gain_lower = paired_lower(gains, tail)
            if gain_lower <= 0. or challenged != expected:
                raise ValueError(f'the fixed witness failed in {family}/{law}')
            if law == 'dynamics' and min(map(len, (base_ages, first_cues, last_cues))) >= 2 and mean(extra) >= .12:
                feedback_families += 1
            rows.append(dict(family=family, regime=law, draws=seeds, ceiling=task.ceiling, witness_gain=mean(gains),
                             witness_lower=gain_lower, best_single_gain=mean(single_gains),
                             extra_composition_gain=mean(extra), extra_composition_lower=paired_lower(extra, tail),
                             earliest_event=min(base_ages) if moving else (task.horizon - 1) // 2,
                             latest_event=max(base_ages) if moving else (task.horizon - 1) // 2,
                             earliest_first_cue=min(first_cues), latest_first_cue=max(first_cues),
                             earliest_second_cue=min(last_cues), latest_second_cue=max(last_cues),
                             ordinary_control_risk=ordinary[0], ordinary_repair_risk=ordinary[1],
                             challenge_control_risk=challenged[0], challenge_repair_risk=challenged[1],
                             isolated_faults=moving))
    if feedback_families < 2:
        raise ValueError('two dynamic families must have independent verified composition headroom')
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, rows)


def manifest():
    return dict(learner=verify(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(MANIFEST) != manifest():
        raise ValueError('the feedback composition panel changed after registration')
    return file_hash(MANIFEST)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headroom', type=Path, required=True)
    headroom(parser.parse_args().headroom)
