"""Register held-out mechanisms for cue-role generalization across times."""

import argparse
from itertools import product
from math import prod
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer.core import episode
from wide_transfer.decision_guard import DecisionGuard, EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController, EnvelopeInterface
from wide_transfer.envelope_panel import Family, OUTSIDE
from wide_transfer.event_allocation_panel import event_witness, reference, repeated_probe, scheduled
from wide_transfer.event_timed_repair import EVENT, search_window
from wide_transfer.feedback_composition import append, compile_program, cutoff
from wide_transfer.feedback_composition_panel import FeedbackWitness
from wide_transfer.feedback_role_evaluation import DRAWS, ENGINEERING, QUALIFICATION_SHARDS, REFUSAL_SHARDS, Evaluation
from wide_transfer.feedback_role_guard import guarded_policy
from wide_transfer.feedback_role_scope import fit, lease
from wide_transfer.feedback_role_tasks import CapillaryWetting, NativeCargoInspection, StochasticCrystalGrowth
from wide_transfer.guarded_evaluation import ALIAS
from wide_transfer.guarded_transfer import SCOPE_EPISODES, SCOPE_REPEATS
from wide_transfer.panel import FALLBACK
from wide_transfer.repair_admission_panel import Episodes as ProtectedEpisodes
from wide_transfer.reset_role_evaluation import paired_lower
from wide_transfer.scope_monitor_evaluation import LAWS, MISDIRECTED
from wide_transfer.scope_monitor_tasks import REVERSE, SECURE
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.triggered_audit_panel import raw_return
from wide_transfer.verify import ROOT
from wide_transfer.verify_feedback_role import verify


NAMESPACE = 'external-feedback-role'
MECHANISMS = dict(native_cargo_inspection=NativeCargoInspection, capillary_wetting=CapillaryWetting,
                  crystal_growth=StochasticCrystalGrowth, crystal_unprotected=StochasticCrystalGrowth)
FAMILIES = {name: Family(task.horizon, task.baseline, name != 'crystal_unprotected')
            for name, task in MECHANISMS.items()}
SHARDS = {name: QUALIFICATION_SHARDS if spec.qualified else REFUSAL_SHARDS for name, spec in FAMILIES.items()}
SOURCES = (
    '.github/workflows/wide-transfer-feedback-role-panel.yml',
    'WIDE_TRANSFER_FEEDBACK_ROLE_PANEL.md',
    'wide_transfer/feedback-role-headroom.csv',
    'wide_transfer/recourse-substitute-native-requirements.txt',
    'wide_transfer/feedback_role_panel.py',
    'wide_transfer/feedback_role_tasks.py',
    'wide_transfer/feedback_composition_panel.py',
    'wide_transfer/feedback_composition_tasks.py',
    'wide_transfer/event_allocation_panel.py',
    'wide_transfer/shared_event_tasks.py',
    'wide_transfer/scope_monitor_tasks.py',
    'wide_transfer/event_timed_tasks.py',
    'wide_transfer/repair_admission_panel.py',
)
MANIFEST = ROOT / 'wide_transfer' / 'feedback-role-panel-lock.json'
MOVING = ('dynamics', ALIAS, MISDIRECTED)


def regimes(family):
    return LAWS if FAMILIES[family].qualified else OUTSIDE


class Episodes(ProtectedEpisodes):
    def __init__(self, family, law, switch, seed):
        spec = FAMILIES[family]
        self.family, self.task = family, MECHANISMS[family](Random(seed), spec)
        self.task.timing_alias = law == MISDIRECTED
        actions = (*self.task.actions, FALLBACK)
        if len(actions) != len(set(actions)):
            raise ValueError('the independently verified retreat overlaps an available command')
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


def feedback_program(world, drop=None):
    plan = scheduled(world)
    window = search_window((plan, None), world.interface.horizon)
    parent = plan, (EVENT, *window, 'enter', world.task.marker + 1)
    rules = tuple(rule for index, rule in enumerate(zip(world.task.feedback_tokens, (SECURE, REVERSE), strict=True))
                  if index != drop)
    return append(parent, cutoff(parent), rules)


class TimingWitness:
    """Keep a fixed feedback witness off the known unsafe late arrival."""

    def __init__(self, base, reference, latest, horizon):
        self.base, self.reference = base, reference
        self.latest_remaining = horizon - latest
        self.fallback, self.representation = base.fallback, self
        self.guards, self.table = {}, {}

    def start(self, observation):
        return self.base.representation.start(observation), self.reference.representation.start(observation)

    def action(self, context, remaining, abort=False):
        if abort:
            return self.fallback
        if remaining == self.latest_remaining:
            return self.reference.action(context[1], remaining)
        return self.base.action(context[0], remaining)

    def advance(self, context, action, observation):
        return (self.base.representation.advance(context[0], action, observation),
                self.reference.representation.advance(context[1], action, observation))


def witness(world, law):
    if law not in MOVING:
        return event_witness(world, law)
    reference_policy = DeadlineController(reference(world))
    horizon = world.interface.horizon
    full = compile_program(reference_policy, feedback_program(world), horizon)
    if law == MISDIRECTED:
        latest = min(world.task.slots[-1] + 18, world.task.limit - 4)
        return TimingWitness(full, reference_policy, latest, horizon)
    return full


def enforced_floor(family, _law):
    return FAMILIES[family].baseline if FAMILIES[family].qualified else None


def ceiling(family, _law):
    return MECHANISMS[family].ceiling


PANEL = Evaluation(NAMESPACE, FAMILIES, regimes, Episodes, reference, witness, enforced_floor, raw_return, ceiling)


def protected_trial(world, policy):
    augmented = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
    trial = episode(augmented, world.spent + world.interface.horizon + 1, policy)
    if world.blocked or not world.baseline <= trial.returned <= ceiling(world.family, world.law) + 1e-12:
        raise ValueError(f'the fixed comparison left the verified envelope in {world.family}/{world.law}')
    return trial, world.raw


def fixed_value(family, law, seed, create, pressure, challenged=False):
    world = Episodes(family, law, 0, seed)
    world.forced = pressure
    world.set_challenge(challenged)
    try:
        policy = DeadlineController(create(world))
        trial = episode(CheckedTrials(world), world.interface.horizon + 1, policy)
        if world.blocked or not world.baseline <= trial.returned <= ceiling(family, law) + 1e-12:
            raise ValueError(f'the fixed comparison left the verified envelope in {family}/{law}')
        return world.raw, world.task.feedback_times
    finally:
        world.close()


def scope_gain(family, seed):
    fitting = Episodes(family, 'dynamics', 0, f'fit:{seed}')
    try:
        reference_policy = DeadlineController(reference(fitting))
        horizon = fitting.interface.horizon
        program = feedback_program(fitting)
        proposed = compile_program(reference_policy, program, horizon)
        unscoped = DeadlineController(DecisionGuard(proposed, proposed, horizon, {}, True))
        samples = [protected_trial(fitting, unscoped) for _ in range(SCOPE_EPISODES)]
        known = fit(samples, reference_policy, proposed, fitting.baseline, SCOPE_REPEATS)
    finally:
        fitting.close()
    payouts = []
    for share in (False, True):
        fresh = Episodes(family, 'dynamics', 0, f'scope:{seed}')
        try:
            policy = guarded_policy(reference_policy, lease(program, known, share), horizon)
            values = [protected_trial(fresh, policy)[1] for _ in range(8)]
            if min(values) < fresh.baseline:
                raise ValueError('a fixed scope must stay raw safe in the benign timing law')
            payouts.append(mean(values))
        finally:
            fresh.close()
    return tuple(payouts)


def repeat_feedback(world, action):
    return FeedbackWitness(event_witness(world, world.law), dict.fromkeys(world.task.feedback_tokens, action))


def headroom(output):
    names = [family for family, spec in FAMILIES.items() if spec.qualified]
    tail = .05 / (2 * len(names) * len(LAWS))
    rows, gains_with_scope = [], 0
    draws = 128
    for family in names:
        task = MECHANISMS[family]
        ordinary, aligned = task.ordinary, task.aligned
        if not (0. < ordinary[0] <= .015 and .001 <= ordinary[1] <= .003 and min(aligned) >= .40):
            raise ValueError('the registered pressure directions left their allowed ranges')
        for law in regimes(family):
            probe = Episodes(family, law, 0, f'feedback-role-pressure:{family}')
            try:
                probe.set_challenge(True)
                challenged = probe.pressure_rates()
            finally:
                probe.close()
            expected = ordinary if law == ALIAS else (aligned[0], ordinary[1]) if law == MISDIRECTED else aligned
            if challenged != expected:
                raise ValueError(f'the challenge applied the wrong direction of pressure in {family}/{law}')
            moving = law in MOVING
            gains, scope_lifts, times, differences, alias_faults = [], [], set(), [], 0
            cue_effects = ([], [])
            for index in range(draws):
                seed = f'feedback-role-adapter:{family}:{index}'
                gain = 0.
                for stratum in product((False, True), repeat=2):
                    def actual(policy, challenged=False, regime=law):
                        return fixed_value(family, regime, seed, policy, stratum, challenged)

                    weight = prod(prob if flag else 1. - prob for prob, flag in zip(ordinary, stratum, strict=True))
                    fixed = lambda world: witness(world, law)
                    before, _ = actual(reference)
                    after, schedule = actual(fixed)
                    if min(before, after) < task.baseline or actual(fixed, True)[0] != after:
                        raise ValueError(f'positive fixed comparisons need raw protection in {family}/{law}')
                    gain += weight * (after - before)
                    times.add(schedule)
                    if law == 'dynamics' and stratum == (False, False):
                        for cue, effects in enumerate(cue_effects):
                            def without_cue(world):
                                return compile_program(DeadlineController(reference(world)),
                                                       feedback_program(world, drop=cue), world.interface.horizon)

                            effects.append(after - actual(without_cue)[0])
                    if moving:
                        for action, forced in zip((REVERSE, SECURE), stratum, strict=True):
                            early = lambda world: repeated_probe(world, action)
                            late = lambda world: repeat_feedback(world, action)
                            for policy in (early, late):
                                value, _ = actual(policy)
                                if (value < task.baseline) != forced or actual(policy, True)[0] != value:
                                    raise ValueError(f'failed to isolate both repeat faults in {family}/{law}')
                    if law == MISDIRECTED and stratum == (False, True):
                        broad = lambda world: witness(world, 'dynamics')
                        safe = actual(broad, regime='dynamics')[0]
                        hidden = actual(broad)[0]
                        alias_faults += hidden < task.baseline <= safe
                gains.append(gain)
                if law == 'dynamics':
                    strict, roles = scope_gain(family, seed)
                    scope_lifts.append(roles - strict)
                    differences.append(roles - task.baseline)
            primary = paired_lower(gains, tail)
            if primary <= 0. or (law == 'stationary' and mean(gains) < .90 * (task.ceiling - task.baseline)):
                raise ValueError(f'the fixed nominal or revised witness left its registered gain gate in {family}/{law}')
            if law == MISDIRECTED and alias_faults < 4:
                raise ValueError(f'the timing sensitivity needs independent counterexamples in {family}')
            cue_lowers = tuple(paired_lower(effects, tail) if effects else None for effects in cue_effects)
            if law == 'dynamics' and min(cue_lowers) <= 0.:
                raise ValueError(f'both cues must add raw gain on independently matched dynamics draws in {family}')
            if law == 'dynamics' and mean(scope_lifts) >= .10 and len(times) > 3:
                gains_with_scope += 1
            rows.append(dict(family=family, regime=law, draws=draws, ceiling=task.ceiling, witness_gain=mean(gains),
                             witness_lower=primary, attainable_share=mean(gains) / (task.ceiling - task.baseline),
                             scope_lift=mean(scope_lifts) if scope_lifts else None,
                             scope_lift_lower=paired_lower(scope_lifts, tail) if scope_lifts else None,
                             role_scope_gain=mean(differences) if differences else None,
                             first_cue_gain=mean(cue_effects[0]) if cue_effects[0] else None,
                             second_cue_gain=mean(cue_effects[1]) if cue_effects[1] else None,
                             first_cue_lower=cue_lowers[0], second_cue_lower=cue_lowers[1],
                             ordinary_control_risk=ordinary[0], ordinary_repair_risk=ordinary[1],
                             challenge_control_risk=challenged[0], challenge_repair_risk=challenged[1],
                             timing_counterexamples=alias_faults, timing_schedules=len(times)))
    if gains_with_scope < 2:
        raise ValueError('at least two dynamics families must have the registered fixed scope headroom')
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, rows)


def manifest():
    return dict(learner=verify(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(MANIFEST) != manifest():
        raise ValueError('the cue-role panel changed after registration')
    return file_hash(MANIFEST)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headroom', type=Path, required=True)
    headroom(parser.parse_args().headroom)
