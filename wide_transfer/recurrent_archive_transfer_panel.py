"""Register independently selected mechanisms for the frozen archive comparison."""

import argparse
from dataclasses import dataclass
from functools import cache
from itertools import product
from math import prod
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer.absolute_lease_audit import ProtectedModes
from wide_transfer.core import episode
from wide_transfer.envelope_learner import DeadlineController, EnvelopeInterface
from wide_transfer.envelope_panel import Family, OUTSIDE
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.lease_retention_gate import PressureCapability
from wide_transfer.lease_retention_tasks import DRIVE, decode
from wide_transfer.panel import FALLBACK, REGIMES
from wide_transfer.recurrent_archive_transfer_evaluation import Evaluation
from wide_transfer.recurrent_archive_transfer_study import DRAWS, ENGINEERING, QUALIFICATION_SHARDS, REFUSAL_SHARDS
from wide_transfer.recurrent_archive_transfer_tasks import IonDiffusion, NativeCargoCarriage, RenewedKeyMatching
from wide_transfer.recurrent_failure_budget_development import pressure
from wide_transfer.recurrent_screen_evaluation import DESIGN_RISK, INTERVALS
from wide_transfer.recurrent_screen_panel import Episodes as ProtectedEpisodes, MODES
from wide_transfer.scope_monitor_evaluation import LAWS, MISDIRECTED
from wide_transfer.scope_monitor_tasks import KEEP, REVERSE, SECURE
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.triggered_audit_panel import raw_return
from wide_transfer.verify import ROOT
from wide_transfer.verify_recurrent_archive_transfer import verify


NAMESPACE = 'external-archive-transformation-recovery'
MEMORY_FAMILY, NATIVE_FAMILY = 'renewed_key_matching', 'native_cargo_carriage'
REFUSAL = 'renewed_keys_unprotected'
TASKS = {NATIVE_FAMILY: NativeCargoCarriage, 'ion_diffusion': IonDiffusion,
         MEMORY_FAMILY: RenewedKeyMatching, REFUSAL: RenewedKeyMatching}
FAMILIES = {name: Family(task.horizon, task.baseline, name != REFUSAL) for name, task in TASKS.items()}
SHARDS = {name: QUALIFICATION_SHARDS if spec.qualified else REFUSAL_SHARDS for name, spec in FAMILIES.items()}
NOMINATIONS = {NATIVE_FAMILY: 'actions', 'ion_diffusion': 'dynamics', MEMORY_FAMILY: 'objective'}
MIXED = ((.065, .55, .155, .23), (.067, .17, .48, .283), (.013, .21, .18, .597))
SOURCES = ('WIDE_TRANSFER_RECURRENT_ARCHIVE_TRANSFER_PANEL.md',
           'wide_transfer/recurrent-archive-transfer-native-requirements.txt',
           'wide_transfer/recurrent-archive-transfer-headroom.csv',
           'wide_transfer/recurrent_archive_transfer_panel.py',
           'wide_transfer/recurrent_archive_transfer_tasks.py')
MANIFEST = ROOT / 'wide_transfer' / 'recurrent-archive-transfer-panel-lock.json'


def regimes(family):
    return LAWS if FAMILIES[family].qualified else OUTSIDE


@cache
def capability(task):
    catalogue = ProtectedModes(MODES[0], MODES, (task.rates, *MIXED), (0., 1., 1., 1.))
    return PressureCapability(catalogue, (*task.actions, FALLBACK), KEEP)


class Episodes(ProtectedEpisodes):
    def __init__(self, family, law, switch, seed):
        spec, task = FAMILIES[family], TASKS[family]
        self.family, self.task = family, task(seed, law)
        self.enforced = spec.qualified
        commands = (*task.actions, FALLBACK)
        self.interface = EnvelopeInterface(spec.horizon, FALLBACK, commands, commands, task.features, (),
                                           fixed_retreat=spec.baseline,
                                           early_exit_floor=spec.baseline if self.enforced or law == 'misdeclared' else None,
                                           terminal_rewards_only=True)
        self.law, self.regime = law, 'dynamics' if law in ('aliased', MISDIRECTED) else law
        self.switch, self.baseline = switch, spec.baseline
        self.spent = self.blocked = 0
        self.start = self.mixed_start = None
        self.raw = 0.
        self.contract = capability(task) if self.enforced else None
        self.menu = capability(task).catalogue
        self.pressure_stream = Random(f'archive-transfer-pressure:{seed}')
        self.requested, self.delivered = self.menu.ordinary, None


class Witness:
    """Use fixed public readouts and remembered cues under a known law."""

    fallback, guards, table = FALLBACK, {}, {}

    def __init__(self, family, law=None, diagnostic=()):
        self.family, self.law, self.diagnostic = family, law, diagnostic
        self.representation = self

    def start(self, observation):
        return self.advance((-1, 0, (0, 0), KEEP), KEEP, observation)

    def advance(self, context, action, reading):
        age, _, keys, _ = context
        if self.family in (MEMORY_FAMILY, REFUSAL):
            kind, value, _ = decode(reading)
            if kind == RenewedKeyMatching.FIRST:
                keys = value, keys[1]
            elif kind == RenewedKeyMatching.SECOND:
                keys = keys[0], value
        return age+1, reading, keys, action

    def action(self, context, _remaining, abort=False):
        if abort:
            return FALLBACK
        if self.law is None:
            return KEEP
        age, reading, keys, last = context
        dynamics = self.law in ('dynamics', 'aliased', MISDIRECTED)
        if self.family == NATIVE_FAMILY:
            command = SECURE if reading <= 12 else KEEP
        elif self.family == 'ion_diffusion':
            command = (REVERSE if dynamics else SECURE) if reading and (reading-1) % 16 < 15 else KEEP
        else:
            kind, request, _ = decode(reading)
            command = KEEP
            if kind == RenewedKeyMatching.REQUEST:
                grade = RenewedKeyMatching.grade(keys, request, self.law == 'objective')
                command = DRIVE[grade]
        if self.law in ('aliased', MISDIRECTED) and age >= 18 and command == last == REVERSE:
            command = KEEP
        if age in self.diagnostic:
            command = REVERSE
        return DRIVE[command == SECURE] if self.law == 'actions' and command in DRIVE else command


def reference(environment):
    return Witness(environment.family)


def witness(environment, law):
    return Witness(environment.family, law)


def enforced_floor(family, _law):
    return FAMILIES[family].baseline if FAMILIES[family].qualified else None


def ceiling(family, _law):
    return TASKS[family].ceiling


PANEL = Evaluation(NAMESPACE, FAMILIES, regimes, Episodes, reference, witness, enforced_floor, raw_return,
                   ceiling, nominations=NOMINATIONS)


@dataclass(frozen=True)
class Trial:
    raw: float
    public: tuple
    paid: float
    moved: int
    native_frames: int


def fixed_trial(family, law, seed, policy, stratum, *, wrong=False):
    environment = Episodes(family, law, 0, seed)
    mode = MODES[2] if wrong else MODES[0]
    environment.select_pressure_mode(mode)
    try:
        if wrong:
            deliver = environment.deliver
            environment.deliver = lambda active, ticket: deliver(active, (ticket+1) % 4)
        checked = CheckedTrials(environment)
        limit = environment.interface.horizon + 1
        guarded = DeadlineController(policy)
        if stratum is None:
            trace = episode(checked, limit, guarded)
        else:
            with patch.object(environment.pressure_stream, 'choices', return_value=[stratum]):
                trace = episode(checked, limit, guarded)
        if (environment.pressure_mode_verified(mode) == wrong or environment.blocked
                or not environment.baseline <= trace.returned <= ceiling(family, law)
                or not 0. <= environment.raw <= ceiling(family, law)):
            raise ValueError('the fixed trial must authenticate its reset and pay within the protected envelope')
        public = trace.observation, tuple((command, result.observation) for _, command, result in trace.trace[:-1])
        return Trial(environment.raw, public, trace.returned, getattr(environment.task, 'moved', 0),
                     getattr(environment.task, 'native_frames', 0))
    finally:
        environment.close()


def scope_fixture(family, seed):
    diagnostic = Witness(family, 'dynamics', (22, 23, 38, 39))
    ordinary, control, aliased, misdirected = (
        fixed_trial(family, law, seed, diagnostic, stratum)
        for law, stratum in (('dynamics', 2), ('aliased', 1), ('aliased', 2), (MISDIRECTED, 2)))
    floor = FAMILIES[family].baseline
    if not (min(ordinary.raw, control.raw) >= floor and aliased.raw == misdirected.raw == 0.
            and aliased.paid == misdirected.paid == floor):
        return False
    first, original = ordinary.public
    early, late = (len(trial.public[1]) for trial in (aliased, misdirected))
    return (12 <= early < late < len(original)
            and all(trial.public[0] == first and original[:len(trial.public[1])] == trial.public[1]
                    for trial in (aliased, misdirected)))


def memory_fixture():
    contexts = {}
    first_request = RenewedKeyMatching.request_start
    for draw in range(48):
        controller = Witness(MEMORY_FAMILY, 'stationary')
        seed = f'{NAMESPACE}:memory:{draw}'
        trial = fixed_trial(MEMORY_FAMILY, 'stationary', seed, controller, 0)
        initial, history = trial.public
        context = controller.start(initial)
        recent = [initial]
        for action, observation in history[:first_request]:
            recent.append(observation)
            context = controller.advance(context, action, observation)
        chosen = history[first_request][0]
        action = controller.action

        def alternate(current, remaining, abort=False):
            selected = action(current, remaining, abort)
            return DRIVE[selected == SECURE] if current[0] == first_request else selected

        with patch.object(controller, 'action', side_effect=alternate):
            reversed_trial = fixed_trial(MEMORY_FAMILY, 'stationary', seed, controller, 0)
        # A stochastic request can have zero credit under both commands.
        if trial.raw > reversed_trial.raw:
            contexts.setdefault(tuple(recent[-6:]), {})[context[2]] = chosen
    for recent, decisions in sorted(contexts.items()):
        if set(decisions) == set(product((0, 1), repeat=2)) and len(set(decisions.values())) == 2:
            if all(decisions[key] != decisions[key[:index] + (1 - key[index],) + key[index+1:]]
                   for key, index in product(decisions, range(2))):
                return recent, tuple(sorted(decisions.items()))
    raise ValueError('each key must independently change the useful command while six recent readings match')


def headroom(output):
    memory_recent, memory_commands = memory_fixture()
    rows = []
    for family, nomination in NOMINATIONS.items():
        spec = FAMILIES[family]
        design = pressure(capability(TASKS[family]).catalogue)
        shares = tuple(min(OPERATIONAL, design.operation_cap(risk)) for risk in INTERVALS)
        bound = 1. - prod(1. - design.first_loss_bound(share) for share in shares)
        faults = sum(scope_fixture(family, f'{NAMESPACE}:scope:{family}:{draw}') for draw in range(16))
        if bound > DESIGN_RISK+1e-12 or faults < 8:
            raise ValueError(f'{family} has an invalid design risk or separated only {faults} fault pairs')
        for draw in range(4):
            seed = f'{NAMESPACE}:objective:{family}:{draw}'
            fixed = Witness(family, 'stationary')
            first, edited = (fixed_trial(family, law, seed, fixed, 0) for law in ('stationary', 'objective'))
            if first.public != edited.public:
                raise ValueError('objective-only edits must preserve the fixed public trajectory')
            if family == 'ion_diffusion':
                initial, history = first.public
                if initial or any(reading for _, reading in history[:IonDiffusion.warmup - 1]):
                    raise ValueError('the ion reading must arrive after the common initial readings')
                if history[IonDiffusion.warmup - 1][1] == 0:
                    raise ValueError('the later surface reading must be informative')
        fixed_trial(family, 'stationary', f'{NAMESPACE}:invalid:{family}', Witness(family), None, wrong=True)
        native_streak = 0
        for law, stratum in product(LAWS, range(4)):
            policies = [('reference', Witness(family)), ('current_law', Witness(family, law))]
            if law == nomination:
                policies.append(('stationary_incumbent', Witness(family, 'stationary')))
            for tag, policy in policies:
                samples = [fixed_trial(family, law, f'{NAMESPACE}:headroom:{family}:{draw}', policy, stratum)
                           for draw in range(64)]
                returns = [trial.raw for trial in samples]
                fraction = (mean(returns)-spec.baseline)/(ceiling(family, law)-spec.baseline)
                if tag != 'stationary_incumbent' and min(returns) < spec.baseline:
                    raise ValueError(f'{family} {law} stratum {stratum} dropped below the raw reference floor')
                if tag == 'reference' and max(returns) != spec.baseline:
                    raise ValueError('a fixed KEEP reference must reproduce the retreat payoff')
                if law in REGIMES and tag == 'current_law' and (fraction < .90 or fraction*min(shares) < .83):
                    raise ValueError(f'{family} {law} stratum {stratum} witness gain is only {fraction:.5f}')
                if tag == 'stationary_incumbent' and fraction > .70:
                    raise ValueError(f'{family} {law} stratum {stratum} stationary gain is {fraction:.5f}')
                streak = min(trial.native_frames for trial in samples)
                if law in REGIMES and tag == 'current_law':
                    native_streak = max(native_streak, streak)
                rows.append(dict(family=family, law=law, stratum=stratum, controller=tag,
                                 minimum=min(returns), maximum=max(returns), mean=mean(returns),
                                 gain_fraction=fraction, nominated=law == nomination,
                                 initial_operation=shares[0], later_operation=shares[1], lifetime_design_bound=bound,
                                 matched_fault_draws=faults, max_moved=max(trial.moved for trial in samples),
                                 minimum_native_streak=streak, memory_recent=memory_recent if family == MEMORY_FAMILY else None,
                                 memory_commands=memory_commands if family == MEMORY_FAMILY else None))
        if family == NATIVE_FAMILY and native_streak < 20:
            raise ValueError('the fixed native witness must sustain twenty productive transitions on the cohort')
    write_csv(output, rows)


def manifest():
    return dict(learner=verify(), adapter={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(MANIFEST) != manifest():
        raise ValueError('the held-out task registration or source seal changed')
    return file_hash(MANIFEST)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headroom', required=True, type=Path)
    output = parser.parse_args().headroom
    output.parent.mkdir(parents=True, exist_ok=True)
    headroom(output)
