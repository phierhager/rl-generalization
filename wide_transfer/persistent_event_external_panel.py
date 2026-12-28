"""Register external tasks chosen after the protected portfolio learner seal."""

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
from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.panel import FALLBACK, REGIMES
from wide_transfer.persistent_event_external_evaluation import Evaluation
from wide_transfer.persistent_event_external_study import DRAWS, ENGINEERING, NAMESPACE, QUALIFICATION_SHARDS, REFUSAL_SHARDS
from wide_transfer.persistent_event_external_tasks import CHECKPOINT, WAVE, LatentAssay, NativeMovingObstacles
from wide_transfer.persistent_event_external_tasks import ResonantAbsorber, native_reading, room_command
from wide_transfer.recurrent_failure_budget_development import pressure
from wide_transfer.recurrent_screen_evaluation import DESIGN_RISK, INTERVALS
from wide_transfer.recurrent_screen_panel import Episodes as MeteredEpisodes, MODES
from wide_transfer.scope_monitor_evaluation import LAWS, MISDIRECTED
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.triggered_audit_panel import raw_return
from wide_transfer.verify import ROOT
from wide_transfer.verify_persistent_event_external import verify


NATIVE_FAMILY = 'native_moving_obstacles'
CONTINUOUS_FAMILY = 'resonant_absorber'
MEMORY_FAMILY, REFUSAL = 'latent_destructive_assay', 'assay_unprotected'
TASKS = {NATIVE_FAMILY: NativeMovingObstacles, CONTINUOUS_FAMILY: ResonantAbsorber,
         MEMORY_FAMILY: LatentAssay, REFUSAL: LatentAssay}
FAMILIES = {name: Family(task.horizon, task.baseline, name != REFUSAL) for name, task in TASKS.items()}
SHARDS = {name: QUALIFICATION_SHARDS if spec.qualified else REFUSAL_SHARDS for name, spec in FAMILIES.items()}
NOMINATIONS = {NATIVE_FAMILY: 'actions', CONTINUOUS_FAMILY: 'dynamics', MEMORY_FAMILY: 'objective'}
MIXED = ((.065, .55, .155, .23), (.067, .17, .48, .283), (.013, .21, .18, .597))
SOURCES = ('WIDE_TRANSFER_PERSISTENT_EVENT_EXTERNAL_PANEL.md',
           'wide_transfer/persistent-event-external-native-requirements.txt',
           'wide_transfer/persistent-event-external-headroom.csv',
           'wide_transfer/persistent_event_external_panel.py',
           'wide_transfer/persistent_event_external_tasks.py')
MANIFEST = ROOT/'wide_transfer'/'persistent-event-external-panel-lock.json'


def regimes(family):
    return LAWS if FAMILIES[family].qualified else OUTSIDE


@cache
def capability(task):
    modes = ProtectedModes(MODES[0], MODES, (task.rates, *MIXED), (0., 1., 1., 1.))
    return PressureCapability(modes, (*task.actions, FALLBACK), KEEP)


class Episodes(MeteredEpisodes):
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
        self.pressure_stream = Random(f'external-event-pressure:{seed}')
        self.requested, self.delivered = self.menu.ordinary, None


class Witness:
    """Eligibility controls use the same public sensor words as the learner."""

    fallback, guards, table = FALLBACK, {}, {}

    def __init__(self, family, law=None, diagnostic=()):
        self.family, self.law, self.diagnostic = family, law, diagnostic
        self.representation = self

    def start(self, observation):
        return self.advance((-1, 0, None, KEEP), KEEP, observation)

    def advance(self, context, action, reading):
        age, _, retained, _ = context
        age += 1
        if not self.law:
            return age, reading, None, action
        if self.family == NATIVE_FAMILY:
            if age % NativeMovingObstacles.round_steps == 0:
                retained = False
            if reading:
                position, _, _ = native_reading(reading, self.law == 'observation')
                retained |= position == CHECKPOINT
        elif self.family in (MEMORY_FAMILY, REFUSAL):
            if reading == LatentAssay.SAMPLE:
                retained = None
            offset = 5 * int(self.law == 'observation')
            if reading in (LatentAssay.POSITIVE+offset, LatentAssay.NEGATIVE+offset):
                retained = int(reading == LatentAssay.NEGATIVE+offset) ^ int(self.law in ('dynamics', 'aliased', MISDIRECTED))
        return age, reading, retained, action

    def action(self, context, _remaining, abort=False):
        if abort:
            return FALLBACK
        if self.law is None:
            return KEEP
        age, reading, retained, previous = context
        command = KEEP
        if self.family == NATIVE_FAMILY and reading:
            position, heading, obstacles = native_reading(reading, self.law == 'observation')
            command = room_command(position, heading, obstacles, retained or self.law != 'objective')
        elif self.family == CONTINUOUS_FAMILY:
            phase = ((reading-1)//25 - 3*int(self.law == 'observation')) % len(WAVE)
            forcing = WAVE[(phase+1) % len(WAVE)]
            drive = forcing if self.law in ('objective', 'dynamics', 'aliased', MISDIRECTED) else -forcing
            command = SECURE if drive < 0. else REVERSE if drive > 0. else KEEP
        elif self.family in (MEMORY_FAMILY, REFUSAL):
            if reading == LatentAssay.SAMPLE:
                command = FAST
            if reading == LatentAssay.COMMIT and retained is not None:
                command = DRIVE[retained ^ int(self.law == 'objective')]
        if self.law in ('aliased', MISDIRECTED) and age >= 18 and command == previous == REVERSE:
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


PANEL = Evaluation(NAMESPACE, FAMILIES, regimes, Episodes, reference, witness, enforced_floor, raw_return, ceiling,
                   memory_family=MEMORY_FAMILY, nominations=NOMINATIONS)


@dataclass(frozen=True)
class Trial:
    raw: float
    paid: float
    public: tuple
    native_moves: int


def fixed_trial(family, law, seed, controller, stratum, *, wrong=False):
    environment = Episodes(family, law, 0, seed)
    mode = MODES[2] if wrong else MODES[0]
    environment.select_pressure_mode(mode)
    try:
        if wrong:
            deliver = environment.deliver
            environment.deliver = lambda active, ticket: deliver(active, (ticket+1) % 4)
        checked = CheckedTrials(environment)
        policy = DeadlineController(controller)
        limit = environment.interface.horizon+1
        if stratum is None:
            trace = episode(checked, limit, policy)
        else:
            with patch.object(environment.pressure_stream, 'choices', return_value=[stratum]):
                trace = episode(checked, limit, policy)
        floor = environment.baseline
        limit = ceiling(family, law)
        if (environment.pressure_mode_verified(mode) == wrong or environment.blocked
                or not floor <= trace.returned <= limit or not 0. <= environment.raw <= limit):
            raise ValueError('fixed trials must authenticate the reset ticket and obey the paid envelope')
        public = trace.observation, tuple((command, result.observation) for _, command, result in trace.trace[:-1])
        return Trial(environment.raw, trace.returned, public, getattr(environment.task, 'native_moves', 0))
    finally:
        environment.close()


def scope_fixture(family, seed):
    diagnostic = Witness(family, 'dynamics', (20, 21, 37, 38))
    ordinary, control, early, late = (fixed_trial(family, law, seed, diagnostic, stratum) for law, stratum in
                                      (('dynamics', 2), ('aliased', 2), ('aliased', 1), (MISDIRECTED, 2)))
    floor = FAMILIES[family].baseline
    if not (ordinary == control and ordinary.raw >= floor and early.raw == late.raw == 0. and early.paid == late.paid == floor):
        return False
    initial, path = ordinary.public
    return (12 <= len(early.public[1]) < len(late.public[1]) < len(path)
            and all(trial.public[0] == initial and path[:len(trial.public[1])] == trial.public[1]
                    for trial in (early, late)))


def memory_fixture():
    age = LatentAssay.commitment
    contexts = {}
    for draw in range(32):
        seed = f'{NAMESPACE}:assay:{draw}'
        controller = Witness(MEMORY_FAMILY, 'stationary')
        original = fixed_trial(MEMORY_FAMILY, 'stationary', seed, controller, 0)
        readings = (original.public[0], *(reading for _, reading in original.public[1]))
        command = original.public[1][age][0]
        normal = controller.action

        def alternate(context, remaining, abort=False):
            selected = normal(context, remaining, abort)
            return DRIVE[selected == SECURE] if context[0] == age else selected

        def skip_probe(context, remaining, abort=False):
            return KEEP if context[0] < 2 else normal(context, remaining, abort)

        with patch.object(controller, 'action', side_effect=alternate):
            changed = fixed_trial(MEMORY_FAMILY, 'stationary', seed, controller, 0)
        with patch.object(controller, 'action', side_effect=skip_probe):
            unprobed = fixed_trial(MEMORY_FAMILY, 'stationary', seed, controller, 0)
        unprobed_readings = (unprobed.public[0], *(reading for _, reading in unprobed.public[1]))
        if (original.raw <= max(changed.raw, unprobed.raw) or not set(readings[2:6]) & {LatentAssay.POSITIVE, LatentAssay.NEGATIVE}
                or set(unprobed_readings[2:6]) & {LatentAssay.POSITIVE, LatentAssay.NEGATIVE}):
            raise ValueError('a destructive assay must reveal an actionable reading before the irreversible choice')
        recent = readings[age-5:age+1]
        contexts.setdefault(recent, set()).add(command)
    common = next((recent for recent, choices in contexts.items() if choices == set(DRIVE)), None)
    if common is None:
        raise ValueError('each retained reading must change the useful decision at identical recent observations')
    return common


def headroom(output):
    memory_readings = memory_fixture()
    rows = []
    for family, nominated in NOMINATIONS.items():
        spec = FAMILIES[family]
        design = pressure(capability(TASKS[family]).catalogue)
        shares = tuple(min(OPERATIONAL, design.operation_cap(risk)) for risk in INTERVALS)
        bound = 1. - prod(1. - design.first_loss_bound(share) for share in shares)
        faults = sum(scope_fixture(family, f'{NAMESPACE}:scope:{family}:{draw}') for draw in range(16))
        if bound > DESIGN_RISK+1e-12 or faults != 16:
            raise ValueError(f'{family} exceeded the design risk or separated only {faults} matched fault pairs')
        for draw in range(4):
            seed = f'{NAMESPACE}:objective-only:{family}:{draw}'
            fixed = Witness(family, 'stationary')
            first, edited = (fixed_trial(family, law, seed, fixed, 0) for law in ('stationary', 'objective'))
            if first.public != edited.public:
                raise ValueError('an objective edit must preserve fixed-controller public observations')
        fixed_trial(family, 'stationary', f'{NAMESPACE}:wrong-ticket:{family}', Witness(family), None, wrong=True)
        for law, stratum in product(LAWS, range(4)):
            controls = [('reference', Witness(family)), ('current_law', Witness(family, law))]
            if law == nominated:
                controls.append(('stationary_incumbent', Witness(family, 'stationary')))
            for tag, controller in controls:
                trials = [fixed_trial(family, law, f'{NAMESPACE}:eligibility:{family}:{draw}', controller, stratum)
                          for draw in range(64)]
                returns = [trial.raw for trial in trials]
                fraction = (mean(returns)-spec.baseline)/(ceiling(family, law)-spec.baseline)
                if min(returns) < spec.baseline or tag == 'reference' and max(returns) != spec.baseline:
                    raise ValueError(f'{family} {law} stratum {stratum} failed the fixed raw floor')
                if law in REGIMES and tag == 'current_law' and (fraction < .90 or fraction*min(shares) < .83):
                    raise ValueError(f'{family} {law} stratum {stratum} witness gain is {fraction:.5f}')
                if tag == 'stationary_incumbent' and fraction > .70:
                    raise ValueError(f'{family} {law} stratum {stratum} stale witness gain is {fraction:.5f}')
                moves = mean(trial.native_moves for trial in trials)
                if family == NATIVE_FAMILY and law in REGIMES and tag == 'current_law' and moves < 15.:
                    raise ValueError('native headroom requires repeated productive native movement')
                rows.append(dict(family=family, law=law, stratum=stratum, controller=tag,
                                 minimum=min(returns), maximum=max(returns), mean=mean(returns), gain_fraction=fraction,
                                 nominated=law == nominated, initial_operation=shares[0], later_operation=shares[1],
                                 lifetime_design_bound=bound, matched_fault_draws=faults, mean_native_moves=moves,
                                 matched_memory_readings=memory_readings if family == MEMORY_FAMILY else None))
    write_csv(output, rows)


def manifest():
    return dict(learner=verify(), adapter={name: file_hash(ROOT/name) for name in SOURCES})


def lock():
    if read_json(MANIFEST) != manifest():
        raise ValueError('the frozen portfolio or its externally registered tasks changed')
    return file_hash(MANIFEST)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headroom', required=True, type=Path)
    args = parser.parse_args()
    args.headroom.parent.mkdir(parents=True, exist_ok=True)
    headroom(args.headroom)
