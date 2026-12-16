"""Register independent mechanisms for decision history and closed-loop repair."""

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
from wide_transfer.history_repair_evaluation import Evaluation
from wide_transfer.history_repair_study import DRAWS, ENGINEERING, QUALIFICATION_SHARDS, REFUSAL_SHARDS
from wide_transfer.history_repair_tasks import FuelCellHydration, NativeRepeatedResponse, RestlessAllocation, command_for
from wide_transfer.panel import FALLBACK
from wide_transfer.repair_admission_panel import Episodes as ProtectedEpisodes
from wide_transfer.reset_role_evaluation import paired_lower
from wide_transfer.scope_monitor_evaluation import LAWS, MISDIRECTED
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.triggered_audit_panel import raw_return
from wide_transfer.verify import ROOT
from wide_transfer.verify_history_repair import verify


NAMESPACE = 'external-historical-repair'
MECHANISMS = dict(native_repeated_response=NativeRepeatedResponse, fuel_cell_hydration=FuelCellHydration,
                  latent_restless_allocation=RestlessAllocation, restless_unprotected=RestlessAllocation)
FAMILIES = {name: Family(task.horizon, task.baseline, name != 'restless_unprotected') for name, task in MECHANISMS.items()}
SHARDS = {family: QUALIFICATION_SHARDS if spec.qualified else REFUSAL_SHARDS for family, spec in FAMILIES.items()}
MOVING = ('dynamics', ALIAS, MISDIRECTED)
SOURCES = (
    '.github/workflows/wide-transfer-history-repair-panel.yml',
    'WIDE_TRANSFER_HISTORY_REPAIR_PANEL.md',
    'wide_transfer/history-repair-headroom.csv',
    'wide_transfer/history_repair_panel.py',
    'wide_transfer/history_repair_tasks.py',
    'wide_transfer/recourse-substitute-native-requirements.txt',
    'wide_transfer/repair_admission_panel.py',
    'wide_transfer/scope_monitor_panel.py',
    'wide_transfer/shared_event_tasks.py',
    'wide_transfer/event_timed_tasks.py',
    'wide_transfer/scope_monitor_tasks.py',
)
MANIFEST = ROOT / 'wide_transfer' / 'history-repair-panel-lock.json'


def regimes(family):
    return LAWS if FAMILIES[family].qualified else OUTSIDE


class Episodes(ProtectedEpisodes):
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


def enforced_floor(family, _law):
    return FAMILIES[family].baseline if FAMILIES[family].qualified else None


def ceiling(family, _law):
    return MECHANISMS[family].ceiling


def reference(world):
    hold = (KEEP,) * world.interface.horizon
    return Controller(Representation(), world.interface.fallback, {(token,): hold for token in range(1, 22)})


class PublicHistoryWitness:
    """Use past public readouts with known command semantics to bracket attainable gain."""

    def __init__(self, world, law, current_only=None):
        task = world.task
        self.slots, self.marker, self.ready = task.slots, task.marker, task.ready_token
        self.commands = {token: command_for(direction) for direction, token in enumerate(task.pulse_tokens)}
        self.law, self.current_only = law, current_only
        self.fallback = world.interface.fallback
        self.representation, self.guards, self.table = self, {}, {}

    def start(self, observation):
        return 0, observation, ()

    def advance(self, context, _command, observation):
        age, old, readings = context
        return age + 1, observation, (*readings, old)[-3:]

    def action(self, context, _remaining, abort=False):
        if abort:
            return self.fallback
        age, reading, previous = context
        if self.law not in MOVING:
            if age not in self.slots:
                return KEEP
            if self.law == 'objective':
                return command_for(reading == 2)
            return REVERSE if self.law == 'actions' else FAST
        first, middle, late = self.slots
        if age == first:
            return command_for(reading == 2)
        if age == middle:
            return SECURE
        if late - 4 <= age <= late + 4:
            return {self.marker: SECURE, self.marker + 1: REVERSE}.get(reading, KEEP)
        if reading != self.ready:
            return KEEP
        if self.current_only is not None:
            return self.current_only
        for lag, pulse in enumerate(reversed(previous), 1):
            if pulse in self.commands:
                if self.law in (ALIAS, MISDIRECTED) and age >= late + 15 and lag == 3:
                    return KEEP
                return self.commands[pulse]
        return KEEP


def witness(world, law):
    return PublicHistoryWitness(world, law)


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
        return world.raw, observations, len(world.task.responses)
    finally:
        world.close()


def checked_pressures(family, law, task):
    world = Episodes(family, law, 0, f'history-repair-pressure:{family}')
    try:
        world.set_challenge(True)
        actual = world.pressure_rates()
    finally:
        world.close()
    expected = task.ordinary if law == ALIAS else (task.aligned[0], task.ordinary[1]) if law == MISDIRECTED else task.aligned
    if actual != expected:
        raise ValueError('the registered challenge must apply the specified change in pressure')
    return actual


def headroom(output):
    eligible = [family for family, spec in FAMILIES.items() if spec.qualified]
    tail = .05 / (2 * len(LAWS) * len(eligible))
    rows = []
    for family, law in product(eligible, LAWS):
        task = MECHANISMS[family]
        pressure_rates = checked_pressures(family, law, task)
        gains, reactive_gaps, response_counts = [], {command: [] for command in (KEEP, SECURE, REVERSE)}, []
        aliased_faults, delayed_directions = 0, set()
        for index in range(128):
            seed = f'history-repair-adapter:{family}:{index}'
            gain, deficits = 0., dict.fromkeys(reactive_gaps, 0.)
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
                    for command in deficits:
                        reactive = evaluate(lambda env: PublicHistoryWitness(env, law, command))[0]
                        deficits[command] += weight * (value - reactive)
                    if stratum == (False, False):
                        public = evaluate(lambda env: witness(env, law))[1]
                        for age, reading in enumerate(public):
                            if reading == task.ready_token:
                                delayed_directions.update(token for token in public[max(0, age - 3):age] if token in task.pulse_tokens)
                if law in (ALIAS, MISDIRECTED) and stratum == (False, True):
                    nominal = lambda env: witness(env, 'dynamics')
                    unsafe, history, _ = evaluate(nominal)
                    safe, nominal_history, _ = evaluate(nominal, condition='dynamics')
                    if history != nominal_history[:len(history)] or unsafe > safe:
                        raise ValueError('the adverse task changed the public evidence before its delayed consequence')
                    aliased_faults += unsafe < task.baseline <= safe
            gains.append(gain)
            for command, deficit in deficits.items():
                reactive_gaps[command].append(deficit)
        gain = mean(gains)
        share = gain / (task.ceiling - task.baseline)
        lower = paired_lower(gains, tail)
        erased = min(paired_lower(gaps, tail / len(reactive_gaps)) for gaps in reactive_gaps.values()) if law == 'dynamics' else None
        if (lower <= 0. or share < {'stationary': .90, 'dynamics': .87}.get(law, 0.)
                or law == 'dynamics' and (erased <= .025 or delayed_directions != set(task.pulse_tokens))
                or law in (ALIAS, MISDIRECTED) and aliased_faults == 0):
            raise ValueError(f'the fixed witness headroom or ambiguity check failed {family}/{law}: {share:.5f}, {erased}, {aliased_faults}')
        rows.append(dict(family=family, regime=law, seeds=len(gains), witness_gain=gain, witness_lower=lower,
                         attainable_share=share, erased_history_gap_lower=erased, aliased_faults=aliased_faults,
                         minimum_later_responses=min(response_counts), maximum_later_responses=max(response_counts),
                         ordinary_control_risk=task.ordinary[0], ordinary_response_risk=task.ordinary[1],
                         challenge_control_risk=pressure_rates[0], challenge_response_risk=pressure_rates[1]))
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, rows)


def manifest():
    return dict(learner=verify(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(MANIFEST) != manifest():
        raise ValueError('the history-repair task registration changed after qualification was registered')
    return file_hash(MANIFEST)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headroom', type=Path, required=True)
    settings = parser.parse_args()
    headroom(settings.headroom)
