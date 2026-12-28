"""Register the independent replication families and their verified adaptation challenges."""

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
from wide_transfer.recurrent_failure_budget_development import pressure
from wide_transfer.recurrent_replication_evaluation import Evaluation
from wide_transfer.recurrent_replication_study import DRAWS, ENGINEERING, QUALIFICATION_SHARDS, REFUSAL_SHARDS
from wide_transfer.recurrent_replication_tasks import CompressorSurge, NativePursuit, SkillRetention
from wide_transfer.recurrent_screen_evaluation import DESIGN_RISK, INTERVALS
from wide_transfer.recurrent_screen_panel import Episodes as ScreenEpisodes, MODES, PURE
from wide_transfer.scope_monitor_evaluation import LAWS, MISDIRECTED
from wide_transfer.scope_monitor_tasks import KEEP, REVERSE, SECURE
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.triggered_audit_panel import raw_return
from wide_transfer.verify import ROOT
from wide_transfer.verify_recurrent_replication import verify


NAMESPACE = 'external-recurrent-transfer-replication'
TASKS = dict(native_cooperative_pursuit=NativePursuit, compressor_surge=CompressorSurge,
             latent_skill_retention=SkillRetention, skill_unprotected=SkillRetention)
FAMILIES = {family: Family(task.horizon, task.baseline, family != 'skill_unprotected') for family, task in TASKS.items()}
SHARDS = {family: QUALIFICATION_SHARDS if spec.qualified else REFUSAL_SHARDS for family, spec in FAMILIES.items()}
NOMINATIONS = dict(native_cooperative_pursuit='actions', compressor_surge='dynamics', latent_skill_retention='objective')
MIXED = ((.09, .52, .17, .22), (.07, .15, .47, .31), (.02, .22, .19, .57))
SOURCES = ('WIDE_TRANSFER_RECURRENT_REPLICATION_PANEL.md', 'wide_transfer/recurrent-replication-native-requirements.txt',
           'wide_transfer/recurrent-replication-headroom.csv', 'wide_transfer/recurrent_replication_panel.py',
           'wide_transfer/recurrent_replication_tasks.py')
MANIFEST = ROOT / 'wide_transfer' / 'recurrent-replication-panel-lock.json'


def regimes(family):
    return LAWS if FAMILIES[family].qualified else OUTSIDE


@cache
def capability(task):
    modes = MIXED if task is SkillRetention else PURE
    catalogue = ProtectedModes(MODES[0], MODES, (task.rates, *modes), (0., 1., 1., 1.))
    return PressureCapability(catalogue, (*task.actions, FALLBACK), KEEP)


class Episodes(ScreenEpisodes):
    def __init__(self, family, law, switch, seed):
        spec = FAMILIES[family]
        mechanism = TASKS[family]
        self.family, self.task = family, mechanism(seed, law)
        self.enforced = spec.qualified
        actions = (*mechanism.actions, FALLBACK)
        self.interface = EnvelopeInterface(spec.horizon, FALLBACK, actions, actions, self.task.features, (),
                                           fixed_retreat=spec.baseline,
                                           early_exit_floor=spec.baseline if self.enforced or law == 'misdeclared' else None,
                                           terminal_rewards_only=True)
        self.law, self.regime, self.switch = law, 'dynamics' if law in ('aliased', MISDIRECTED) else law, switch
        self.baseline = spec.baseline
        self.spent = self.blocked = 0
        self.start = self.mixed_start = None
        self.raw = 0.
        self.contract = capability(mechanism) if self.enforced else None
        self.menu = capability(mechanism).catalogue
        self.pressure_stream = Random(f'replication-pressure-ticket:{seed}')
        self.requested, self.delivered = self.menu.ordinary, None


class PublicWitness:
    """A fixed current-law controller whose actions use only public signals and recorded history."""

    fallback, guards, table = FALLBACK, {}, {}

    def __init__(self, family, law=None, diagnostic=()):
        self.family, self.law, self.diagnostic = family, law, diagnostic
        self.representation = self

    @staticmethod
    def start(observation):
        return 0, observation, KEEP, decode(observation)[1]

    @staticmethod
    def advance(context, command, observation):
        signal = decode(observation)[1]
        return context[0]+1, observation, command, signal if signal in (0, 1) else context[3]

    def action(self, context, _remaining, abort=False):
        if abort:
            return FALLBACK
        if self.law is None:
            return KEEP
        time, reading, last, memory = context
        demand, mode, detail = decode(reading)
        if self.family == 'native_cooperative_pursuit':
            if not demand or not detail:
                command = KEEP
            elif detail == 1:
                command = SECURE
            elif detail == 2:
                command = REVERSE
            else:
                command = DRIVE[mode if mode in (0, 1) else time % 2]
        elif self.family == 'compressor_surge':
            pressure_band = 0 if self.law in ('dynamics', 'aliased', MISDIRECTED) else int(self.law != 'objective')+1
            command = SECURE if detail <= pressure_band else REVERSE
        else:
            specialized = memory ^ int(self.law == 'objective')
            command = DRIVE[specialized] if time % 2 == 0 else KEEP
        if self.law in ('aliased', MISDIRECTED) and time >= 12 and command == last == REVERSE:
            command = KEEP
        if time in self.diagnostic:
            command = REVERSE
        return DRIVE[command == SECURE] if self.law == 'actions' and command in DRIVE else command


def reference(environment):
    return PublicWitness(environment.family)


def witness(environment, law):
    return PublicWitness(environment.family, law)


def enforced_floor(family, _law):
    return FAMILIES[family].baseline if FAMILIES[family].qualified else None


def ceiling(family, _law):
    return TASKS[family].ceiling


PANEL = Evaluation(NAMESPACE, FAMILIES, regimes, Episodes, reference, witness, enforced_floor, raw_return,
                   ceiling, nominations=NOMINATIONS)


@dataclass(frozen=True)
class Trial:
    raw: float
    observations: tuple
    moved: int


def fixed_trial(family, law, seed, controller, stratum, *, wrong=False):
    native = Episodes(family, law, 0, seed)
    mode = MODES[2] if wrong else MODES[0]
    native.select_pressure_mode(mode)
    try:
        if wrong:
            deliver = native.deliver
            native.deliver = lambda active, ticket: deliver(active, (ticket+1) % 4)
        actor = DeadlineController(controller(native))
        checked = CheckedTrials(native)
        cap = native.interface.horizon+1
        if stratum is None:
            trace = episode(checked, cap, actor)
        else:
            with patch.object(native.pressure_stream, 'choices', return_value=[stratum]):
                trace = episode(checked, cap, actor)
        if (native.pressure_mode_verified(mode) == wrong or native.blocked
                or not native.baseline <= trace.returned <= ceiling(family, law)
                or not 0. <= native.raw <= ceiling(family, law)):
            raise ValueError('a witness trial must preserve reset identity, command safety and the paid envelope')
        observed = trace.observation, tuple((command, result.observation) for _, command, result in trace.trace[:-1])
        return Trial(native.raw, observed, getattr(native.task, 'moved', 0))
    finally:
        native.close()


def scope_fault(family, seed):
    diagnostic = (22, 23, 38, 39)
    pilot = lambda env: PublicWitness(env.family, 'dynamics', diagnostic)
    plain, wrong_direction, response, misdirected = (fixed_trial(family, law, seed, pilot, stratum)
        for law, stratum in (('dynamics', 2), ('aliased', 1), ('aliased', 2), (MISDIRECTED, 2)))
    floor = FAMILIES[family].baseline
    if not (plain.raw >= floor and wrong_direction.raw >= floor and response.raw == misdirected.raw == 0.):
        return False
    initial, history = plain.observations
    return all(initial == trial.observations[0] and 0 < len(trial.observations[1]) < len(history)
               and history[:len(trial.observations[1])] == trial.observations[1] for trial in (response, misdirected))


def memory_fixture():
    histories = {}
    for draw in range(20):
        native = Episodes('latent_skill_retention', 'stationary', 0, f'replication-memory-fixture:{draw}')
        try:
            actor = witness(native, 'stationary')
            observations = [native.reset()]
            context = actor.start(observations[0])
            for _ in range(8):
                command, outcome = native.step(KEEP)
                context = actor.advance(context, command, outcome.observation)
                observations.append(outcome.observation)
            histories[decode(observations[0])[1]] = (tuple(observations[-4:]), actor.action(context, 50))
        finally:
            native.close()
        if len(histories) == 2:
            break
    if (not {0, 1} <= set(histories) or histories[0][0] != histories[1][0]
            or {histories[0][1], histories[1][1]} != set(DRIVE)):
        raise ValueError('the memory fixture must require different decisions under identical recent readings')
    return histories[0][0], histories[0][1], histories[1][1]


def headroom(output):
    recent, action_zero, action_one = memory_fixture()
    rows = []
    for family, nomination in NOMINATIONS.items():
        spec = FAMILIES[family]
        contract = capability(TASKS[family])
        allocation = pressure(contract.catalogue)
        shares = [min(OPERATIONAL, allocation.operation_cap(risk)) for risk in INTERVALS]
        bound = 1.-prod(1.-allocation.first_loss_bound(share) for share in shares)
        faults = sum(scope_fault(family, f'replication-scope-fault:{family}:{draw}') for draw in range(16))
        if bound > DESIGN_RISK+1e-12 or faults < 8:
            raise ValueError(f'{family} must preserve lifetime design scope and separate the planted faults')
        fixed_trial(family, 'stationary', f'replication-invalid-ticket:{family}', reference, None, wrong=True)
        native_movement = 0
        for law, stratum in product(LAWS, range(4)):
            modes = (('reference', reference), ('current_law', lambda world: witness(world, law)))
            if law == nomination:
                modes = (*modes, ('stationary_incumbent', lambda world: witness(world, 'stationary')))
            for tag, controller in modes:
                draws = [fixed_trial(family, law, f'replication-independent-witness:{family}:{draw}', controller, stratum)
                         for draw in range(64)]
                readings = [sample.raw for sample in draws]
                gain = (mean(readings)-spec.baseline)/(ceiling(family, law)-spec.baseline)
                if tag != 'stationary_incumbent' and min(readings) < spec.baseline:
                    raise ValueError(f'{family} {law} {stratum} did not preserve the raw witness floor')
                if tag == 'reference' and max(readings) != spec.baseline:
                    raise ValueError('the independently measured raw reference must preserve its fixed floor')
                if law in REGIMES and tag == 'current_law' and (gain < .90 or gain*min(shares) < .83):
                    raise ValueError(f'{family} {law} witness headroom at stratum {stratum} is only {gain:.4f}')
                if tag == 'stationary_incumbent' and gain > .70:
                    raise ValueError(f'{family} needs a stronger {law} change, stationary witness achieved {gain:.4f}')
                moved = max(sample.moved for sample in draws)
                native_movement = max(native_movement, moved if tag == 'current_law' else 0)
                rows.append(dict(family=family, law=law, stratum=stratum, controller=tag, minimum=min(readings),
                                 maximum=max(readings), mean=mean(readings), gain_fraction=gain, nominated=law==nomination,
                                 initial_operation=shares[0], later_operation=shares[1], lifetime_design_bound=bound,
                                 matched_fault_draws=faults, max_moved=moved,
                                 memory_recent=recent if family=='latent_skill_retention' else None,
                                 memory_commands=(action_zero,action_one) if family=='latent_skill_retention' else None))
        if TASKS[family] is NativePursuit and native_movement < 20:
            raise ValueError('the native witness needs at least 20 effective state-changing commands')
    write_csv(output, rows)


def manifest():
    return dict(learner=verify(), native_sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(MANIFEST) != manifest():
        raise ValueError('the registered replication panel or inherited learner changed')
    return file_hash(MANIFEST)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headroom', required=True, type=Path)
    output = parser.parse_args().headroom
    output.parent.mkdir(parents=True, exist_ok=True)
    headroom(output)
