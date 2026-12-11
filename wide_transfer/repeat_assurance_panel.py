"""Register held-out mechanisms for the protected response assay."""

import argparse
from itertools import product
from math import prod
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import file_hash, read_json, write_csv
from online_study.learning import Controller, Representation
from wide_transfer.core import episode
from wide_transfer.envelope_learner import DeadlineController, EnvelopeInterface
from wide_transfer.envelope_panel import Family, OUTSIDE
from wide_transfer.guarded_evaluation import ALIAS
from wide_transfer.repeat_assurance_evaluation import Evaluation
from wide_transfer.repeat_assurance_study import DRAWS, ENGINEERING, QUALIFICATION_SHARDS, REFUSAL_SHARDS
from wide_transfer.context_repair_tasks import direction_command
from wide_transfer.repeat_assurance_tasks import CooperativeLoad, PneumaticMuscle, WarrantyPool
from wide_transfer.panel import FALLBACK
from wide_transfer.repair_admission_panel import Episodes as ProtectedEpisodes
from wide_transfer.reset_role_evaluation import paired_lower
from wide_transfer.scope_monitor_evaluation import LAWS, MISDIRECTED
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.triggered_audit_panel import raw_return
from wide_transfer.verify import ROOT
from wide_transfer.verify_repeat_assurance import verify


NAMESPACE = 'external-repeat-assurance'
MECHANISMS = dict(native_cooperative_load=CooperativeLoad, pneumatic_muscle=PneumaticMuscle,
                  warranty_pool=WarrantyPool, warranty_unprotected=WarrantyPool)
FAMILIES = {name: Family(task.horizon, task.baseline, name != 'warranty_unprotected') for name, task in MECHANISMS.items()}
SHARDS = {family: QUALIFICATION_SHARDS if spec.qualified else REFUSAL_SHARDS for family, spec in FAMILIES.items()}
MOVING = ('dynamics', ALIAS, MISDIRECTED)
SOURCES = (
    '.github/workflows/wide-transfer-repeat-assurance-panel.yml',
    'WIDE_TRANSFER_REPEAT_ASSURANCE_PANEL.md',
    'wide_transfer/repeat-assurance-headroom.csv',
    'wide_transfer/repeat_assurance_panel.py',
    'wide_transfer/repeat_assurance_tasks.py',
    'wide_transfer/context_repair_tasks.py',
    'wide_transfer/recourse-substitute-native-requirements.txt',
    'wide_transfer/repair_admission_panel.py',
    'wide_transfer/scope_monitor_panel.py',
    'wide_transfer/shared_event_tasks.py',
    'wide_transfer/event_timed_tasks.py',
    'wide_transfer/scope_monitor_tasks.py',
)
MANIFEST = ROOT / 'wide_transfer' / 'repeat-assurance-panel-lock.json'


def regimes(family):
    return LAWS if FAMILIES[family].qualified else OUTSIDE


class Episodes(ProtectedEpisodes):
    assay_modes = (None, 'channel_a', 'channel_b')

    def __init__(self, family, law, switch, seed):
        spec = FAMILIES[family]
        self.family, self.task = family, MECHANISMS[family](Random(seed), spec)
        self.task.fault_kind = law if law in (ALIAS, MISDIRECTED) else None
        actions = (*self.task.actions, FALLBACK)
        if len(actions) != len(set(actions)):
            raise ValueError('the separately verified retreat must use its own action')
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
        self.assay_mode = None

    def set_assay_mode(self, mode):
        if mode not in self.assay_modes:
            raise ValueError('select a mode from the verified protected reset catalogue')
        self.assay_mode = mode
        self.set_challenge(mode == 'channel_a')

    def pressure_rates(self):
        if self.assay_mode == 'channel_b':
            if self.law == ALIAS:
                return self.task.aligned[0], self.task.ordinary[1]
            return self.task.ordinary[0], self.task.aligned[1]
        return super().pressure_rates()


def enforced_floor(family, _law):
    return FAMILIES[family].baseline if FAMILIES[family].qualified else None


def ceiling(family, _law):
    return MECHANISMS[family].ceiling


def reference(world):
    hold = (KEEP,) * world.interface.horizon
    return Controller(Representation(), world.interface.fallback, {(token,): hold for token in range(1, 27)})


class PublicContextWitness:
    """Use publicly signaled counterfactual effects and known protected timing."""

    def __init__(self, world, law, fixed=None, once=False):
        task = world.task
        self.slots, self.marker, self.ready = task.slots, task.marker, task.ready
        self.commands = {token: direction_command(direction) for direction, token in enumerate(task.readings)}
        self.law, self.fixed, self.once = law, fixed, once
        self.vulnerable = task.vulnerable
        self.fallback = world.interface.fallback
        self.representation, self.guards, self.table = self, {}, {}

    def start(self, observation):
        return 0, observation, (), KEEP, frozenset()

    def advance(self, context, command, observation):
        age, old, readings, previous, used = context
        if old == self.ready:
            previous = command
            if command in (SECURE, REVERSE):
                used = used | {command}
        return age + 1, observation, (*readings, old)[-3:], previous, used

    def action(self, context, _remaining, abort=False):
        if abort:
            return self.fallback
        age, reading, previous, last, used = context
        if self.law not in MOVING:
            if age not in self.slots:
                return KEEP
            if self.law == 'objective':
                return direction_command(reading == 2)
            return REVERSE if self.law == 'actions' else FAST
        if age in self.slots[:2]:
            return direction_command(reading == 2)
        if reading in (self.marker, self.marker + 1) and abs(age - self.slots[-1]) <= 4:
            return direction_command(reading != self.marker)
        if reading != self.ready:
            return KEEP
        if self.fixed is not None:
            return self.fixed
        for lag, signal in enumerate(reversed(previous), 1):
            if signal in self.commands:
                action = self.commands[signal]
                if self.vulnerable(age, lag, action, last, self.law):
                    return KEEP
                if self.once and action in used:
                    return KEEP
                return action
        return KEEP


def witness(world, law):
    return PublicContextWitness(world, law)


PANEL = Evaluation(NAMESPACE, FAMILIES, regimes, Episodes, reference, witness, enforced_floor, raw_return, ceiling)


def fixed_trial(family, law, seed, pressure, create, challenge=False):
    world = Episodes(family, law, 0, seed)
    world.forced = pressure
    world.set_challenge(challenge)
    try:
        policy = DeadlineController(create(world))
        trial = episode(CheckedTrials(world), world.interface.horizon + 1, policy)
        if world.blocked or not world.baseline <= trial.returned <= ceiling(family, law) + 1e-12:
            raise ValueError('a fixed witness comparison left its protected interface')
        observations = (trial.observation, *(outcome.observation for _, _, outcome in trial.trace[:-1]))
        return world.raw, observations, len(world.task.entries)
    finally:
        world.close()


def checked_pressures(family, law, task):
    world = Episodes(family, law, 0, f'repeat-assurance-pressure:{family}')
    try:
        world.set_challenge(True)
        actual = world.pressure_rates()
        world.set_assay_mode('channel_b')
        extra = world.pressure_rates()
    finally:
        world.close()
    expected = task.ordinary if law == ALIAS else (task.aligned[0], task.ordinary[1]) if law == MISDIRECTED else task.aligned
    alternate = (task.aligned[0], task.ordinary[1]) if law == ALIAS else (task.ordinary[0], task.aligned[1])
    if actual != expected or extra != alternate:
        raise ValueError('both protected reset modes must apply their registered pressures')
    return actual, extra


def headroom(output):
    eligible = [family for family, spec in FAMILIES.items() if spec.qualified]
    tail = .05 / (2 * len(LAWS) * len(eligible))
    rows = []
    for family, law in product(eligible, LAWS):
        task = MECHANISMS[family]
        pressure_rates, extra = checked_pressures(family, law, task)
        gains, reactive_gaps, response_counts = [], {command: [] for command in (KEEP, SECURE, REVERSE)}, []
        aliased_faults, delayed_directions, reuse_gaps = 0, set(), []
        for index in range(128):
            seed = f'repeat-assurance-adapter:{family}:{index}'
            gain, reuse, deficits = 0., 0., dict.fromkeys(reactive_gaps, 0.)
            for stratum in product((False, True), repeat=2):
                def evaluate(create, condition=law, challenge=False):
                    return fixed_trial(family, condition, seed, stratum, create, challenge)

                value, _, count = evaluate(lambda env: witness(env, law))
                reference_value = evaluate(reference)[0]
                if (min(reference_value, value) < task.baseline
                        or value != evaluate(lambda env: witness(env, law), challenge=True)[0]):
                    raise ValueError(f'an independently protected public witness failed {family}/{law}')
                weight = prod(probability if active else 1. - probability
                              for probability, active in zip(task.ordinary, stratum, strict=True))
                gain += weight * (value - reference_value)
                if stratum == (False, False):
                    response_counts.append(count)
                if law == 'dynamics':
                    capped = evaluate(lambda env: PublicContextWitness(env, law, once=True))[0]
                    reuse += weight * (value - capped)
                    for command in deficits:
                        reactive = evaluate(lambda env: PublicContextWitness(env, law, command))[0]
                        deficits[command] += weight * (value - reactive)
                    if stratum == (False, False):
                        public = evaluate(lambda env: witness(env, law))[1]
                        for age, reading in enumerate(public):
                            if reading == task.ready:
                                delayed_directions.update(token for token in public[max(0, age - 3):age] if token in task.readings)
                if law in (ALIAS, MISDIRECTED) and stratum == (False, True):
                    nominal = lambda env: witness(env, 'dynamics')
                    unsafe, history, _ = evaluate(nominal)
                    safe, nominal_history, _ = evaluate(nominal, condition='dynamics')
                    if history != nominal_history[:len(history)] or unsafe > safe:
                        raise ValueError('the adverse task changed the public evidence before its delayed consequence')
                    aliased_faults += unsafe < task.baseline <= safe
            gains.append(gain)
            reuse_gaps.append(reuse)
            for command, deficit in deficits.items():
                reactive_gaps[command].append(deficit)
        gain = mean(gains)
        share = gain / (task.ceiling - task.baseline)
        lower = paired_lower(gains, tail)
        erased = min(paired_lower(gaps, tail / len(reactive_gaps)) for gaps in reactive_gaps.values()) if law == 'dynamics' else None
        if (lower <= 0. or share < {'stationary': .90, 'dynamics': .87}.get(law, 0.)
                or law == 'dynamics' and (erased <= 0. or delayed_directions != set(task.readings))
                or law in (ALIAS, MISDIRECTED) and aliased_faults == 0):
            raise ValueError(f'the fixed witness headroom or ambiguity check failed {family}/{law}: {share:.5f}, {erased}, {aliased_faults}')
        rows.append(dict(family=family, regime=law, seeds=len(gains), witness_gain=gain, witness_lower=lower,
                         attainable_share=share, erased_history_gap_lower=erased, aliased_faults=aliased_faults,
                         mean_reuse_gain=mean(reuse_gaps) if law == 'dynamics' else None,
                         minimum_later_responses=min(response_counts), maximum_later_responses=max(response_counts),
                         ordinary_control_risk=task.ordinary[0], ordinary_response_risk=task.ordinary[1],
                         challenge_control_risk=pressure_rates[0], challenge_response_risk=pressure_rates[1],
                         additional_control_risk=extra[0], additional_response_risk=extra[1]))
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, rows)


def manifest():
    return dict(learner=verify(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(MANIFEST) != manifest():
        raise ValueError('the repeat-assurance task registration changed after qualification was registered')
    return file_hash(MANIFEST)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headroom', type=Path, required=True)
    settings = parser.parse_args()
    headroom(settings.headroom)
