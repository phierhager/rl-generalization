"""Register held-out mechanisms for protected substitute learning."""

import argparse
from itertools import product
from math import prod
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import file_hash, read_json, write_csv
from online_study.learning import Controller, Representation
from wide_transfer.compose_decisions_transfer import controller
from wide_transfer.recourse_substitute_evaluation import Evaluation
from wide_transfer.recourse_substitute import compile_program
from wide_transfer.recourse_substitute_tasks import BiomassCompetition, NativeCatch, StreamingRank
from wide_transfer.core import episode
from wide_transfer.envelope_learner import DeadlineController, EnvelopeInterface
from wide_transfer.envelope_panel import OUTSIDE, Family
from wide_transfer.guarded_evaluation import ALIAS
from wide_transfer.panel import FALLBACK, shifted
from wide_transfer.reset_role_evaluation import paired_lower
from wide_transfer.scope_monitor_evaluation import LAWS, MISDIRECTED
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.triggered_audit_panel import RawEpisodes, raw_return
from wide_transfer.verify import ROOT
from wide_transfer.verify_recourse_substitute import verify


NAMESPACE = 'external-recourse-substitute'
DRAWS, ENGINEERING = range(1134800, 1135824), 1136199
MECHANISMS = dict(native_catch=NativeCatch, biomass_competition=BiomassCompetition, streaming_rank=StreamingRank,
                  ranking_unprotected=StreamingRank)
FAMILIES = {name: Family(task.horizon, qualified=name != 'ranking_unprotected') for name, task in MECHANISMS.items()}
SHARDS = dict(native_catch=32, biomass_competition=32, streaming_rank=32, ranking_unprotected=8)
SOURCES = (
    '.github/workflows/wide-transfer-recourse-substitute-panel.yml',
    'WIDE_TRANSFER_RECOURSE_SUBSTITUTE_PANEL.md',
    'wide_transfer/recourse-substitute-headroom.csv',
    'wide_transfer/recourse-substitute-native-requirements.txt',
    'wide_transfer/recourse_substitute_panel.py',
    'wide_transfer/recourse_substitute_tasks.py',
    'wide_transfer/scope_monitor_tasks.py',
    'wide_transfer/triggered_audit_panel.py',
)
MANIFEST = ROOT / 'wide_transfer' / 'recourse-substitute-panel-lock.json'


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
    common, rare = FAST, FAST
    if law in ('dynamics', 'objective', ALIAS, MISDIRECTED):
        common, rare = SECURE, REVERSE
    if law == 'actions':
        common, rare = REVERSE, REVERSE
    rule = ((1, rare), (2, common)) if law == 'observation' else ((1, common), (2, rare))
    return tuple((age, None, rule) for age in world.task.slots)


def witness(world, law):
    return controller(DeadlineController(reference(world)), choices(world, law))


def repeated(world, command, include_middle=False):
    slots = world.task.slots if include_middle else world.task.slots[::2]
    return controller(DeadlineController(reference(world)), tuple((age, command, ()) for age in slots))


def fixed_recourse(world):
    first, last = world.task.slots[::2]
    plan = ((first, SECURE, ()), (last, SECURE, ()))
    return compile_program(DeadlineController(reference(world)), (plan, (first, last, (SECURE,))))


def fixed_remapped(world, substitute):
    first, last = world.task.slots[::2]
    plan = ((first, REVERSE, ()), (last, REVERSE, ()))
    scope = (first, last, (REVERSE,))
    restriction = scope if substitute is None else (*scope, substitute)
    return compile_program(DeadlineController(reference(world)), (plan, restriction))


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


def best_fixed(family, seeds):
    floor = FAMILIES[family].baseline
    means = []
    for commands in product((KEEP, SECURE, REVERSE), repeat=3):
        def create(world):
            plan = tuple((age, command, ()) for age, command in zip(world.task.slots, commands, strict=True))
            return controller(DeadlineController(reference(world)), plan)

        returns = [fixed_value(family, 'dynamics', seed, create, (True, True)) for seed in seeds]
        if min(returns) >= floor:
            means.append(mean(returns))
    if not means:
        raise ValueError(f'the context-blind comparator had no feasible fixed program in {family}')
    return max(means)


def headroom(output):
    names = [family for family, spec in FAMILIES.items() if spec.qualified]
    tail = .05 / (4 * len(names) * len(LAWS))
    seeds = 64
    rows, sufficient, rescued_families, substituted_families = [], 0, 0, 0
    for family in names:
        task = MECHANISMS[family]
        ordinary, aligned = task.ordinary, task.aligned
        if not (.001 <= ordinary[1] <= .003 and ordinary[0] <= .015 and min(aligned) >= .40):
            raise ValueError(f'the two hazards did not have their registered ranges in {family}')
        tokens = [f'recourse-substitute-adapter:{family}:{index}' for index in range(seeds)]
        fixed = best_fixed(family, tokens)
        for law in regimes(family):
            verify_fault = law in ('dynamics', ALIAS, MISDIRECTED)
            task_floor = FAMILIES[family].baseline
            gains, witness_values, fragile_gains, completed, recourse_gains, substitute_gains = [], [], [], [], [], []
            for index, seed in enumerate(tokens):
                gain = candidate_value = fragile_gain = recourse_gain = substitute_gain = 0.
                for stratum in product((False, True), repeat=2):
                    weight = prod(prob if on else 1. - prob for prob, on in zip(ordinary, stratum, strict=True))
                    actual = lambda policy, challenged=False: fixed_value(family, law, seed, policy, stratum, challenged)
                    before, after = actual(reference), actual(lambda world: witness(world, law))
                    if min(before, after) < task_floor or max(before, after) > task.ceiling + 1e-12:
                        raise ValueError(f'the independent reference or witness failed in {family}/{law}/{index}')
                    gain += weight * (after - before)
                    candidate_value += weight * after
                    if law == 'actions':
                        local = lambda world: fixed_remapped(world, None)
                        fitted = lambda world: fixed_remapped(world, SECURE)
                        reference_recourse, substituted = actual(local), actual(fitted)
                        if (min(reference_recourse, substituted) < task_floor
                                or actual(local, True) != reference_recourse or actual(fitted, True) != substituted):
                            raise ValueError(f'substitution violated the remapped fixed comparison in {family}/{stratum}')
                        substitute_gain += weight * (substituted - reference_recourse)
                    if verify_fault:
                        if actual(reference, True) != before or actual(lambda world: witness(world, law), True) != after:
                            raise ValueError(f'the reset mode changed within-stratum payoffs in {family}/{law}')
                        rescued = actual(fixed_recourse)
                        if rescued < task_floor or actual(fixed_recourse, True) != rescued:
                            raise ValueError(f'local fallback failed its fixed fault comparison in {family}/{law}/{stratum}')
                        recourse_gain += weight * (rescued - before)
                        for command, affected in zip((REVERSE, SECURE), stratum, strict=True):
                            policy = lambda world: repeated(world, command)
                            value = actual(policy)
                            if (value < task_floor) != affected or actual(policy, True) != value:
                                raise ValueError(f'the two protected faults did not separate in {family}/{law}/{stratum}')
                            joined = lambda world: repeated(world, command, include_middle=True)
                            middle = lambda world: controller(DeadlineController(reference(world)), ((world.task.slots[1], command, ()),))
                            whole = actual(joined)
                            if whole < task_floor or actual(joined, True) != whole or actual(middle) != before:
                                raise ValueError(f'the intermediate repair needed a complete composition in {family}/{law}/{stratum}')
                            completed.append(whole)
                            if command == SECURE:
                                fragile_gain += weight * (value - before)
                gains.append(gain)
                witness_values.append(candidate_value)
                fragile_gains.append(fragile_gain)
                recourse_gains.append(recourse_gain)
                substitute_gains.append(substitute_gain)
            fitted = Episodes(family, law, 0, f'pressure-weights:{family}')
            try:
                fitted.set_challenge(True)
                challenged = fitted.pressure_rates()
            finally:
                fitted.close()
            registered = ordinary if law == ALIAS else (aligned[0], ordinary[1]) if law == MISDIRECTED else aligned
            lower = paired_lower(gains, tail)
            fragile_lower = paired_lower(fragile_gains, tail) if verify_fault else None
            rescued_lower = paired_lower(recourse_gains, tail) if verify_fault else None
            gap = mean(witness_values) - fixed if verify_fault else None
            if law == 'dynamics' and gap >= .04:
                sufficient += 1
            if law == MISDIRECTED and rescued_lower > 0.:
                rescued_families += 1
            if law == 'actions' and mean(substitute_gains) >= .08:
                substituted_families += 1
            if challenged != registered or lower <= 0. or (verify_fault and fragile_lower <= 0.):
                raise ValueError(f'the fixed evidence failed for {family}/{law}: {lower}, {gap}')
            rows.append(dict(family=family, regime=law, draws=seeds, maximum=task.ceiling, witness_gain=mean(gains),
                             gain_lower=lower, gain_over_fixed=gap, best_fixed=fixed if verify_fault else None,
                             fragile_gain_lower=fragile_lower, completed_repeat_minimum=min(completed, default=None),
                             local_recourse_gain=mean(recourse_gains) if verify_fault else None, local_recourse_lower=rescued_lower,
                             substitute_gain=mean(substitute_gains) if law == 'actions' else None,
                             ordinary_control_risk=ordinary[0], ordinary_candidate_fault=ordinary[1],
                             challenge_control_risk=challenged[0], challenge_candidate_fault=challenged[1],
                             separated_faults=verify_fault))
    if sufficient < 2:
        raise ValueError('two families need verified headroom from observing the decision context')
    if rescued_families < 2:
        raise ValueError('two families need a fixed feasible local repair with positive gain')
    if substituted_families < 2:
        raise ValueError('two remapped families need fixed headroom for learning a substitute')
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, rows)


def manifest():
    return dict(learner=verify(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(MANIFEST) != manifest():
        raise ValueError('the protected substitution panel changed after registration')
    return file_hash(MANIFEST)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headroom', type=Path, required=True)
    args = parser.parse_args()
    headroom(args.headroom)
