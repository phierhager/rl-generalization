"""Register the matched screening study on entirely new family mechanisms."""

import argparse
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
from wide_transfer.panel import FALLBACK, REGIMES, shifted
from wide_transfer.recurrent_failure_budget_development import pressure
from wide_transfer.recurrent_screen_evaluation import DESIGN_RISK, INTERVALS, Evaluation
from wide_transfer.recurrent_screen_study import DRAWS, ENGINEERING, QUALIFICATION_SHARDS, REFUSAL_SHARDS
from wide_transfer.recurrent_screen_tasks import ChromatographicCut, IntermittentCheckpoint, PistonChannel
from wide_transfer.scope_monitor_evaluation import LAWS, MISDIRECTED
from wide_transfer.scope_monitor_tasks import KEEP, REVERSE, SECURE
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.triggered_audit_panel import RawEpisodes, raw_return
from wide_transfer.verify import ROOT
from wide_transfer.verify_recurrent_screen import verify


NAMESPACE = 'external-recurrent-candidate-screen'
TASKS = dict(native_piston_channel=PistonChannel, chromatographic_cut=ChromatographicCut,
             intermittent_checkpoint=IntermittentCheckpoint, checkpoint_unprotected=IntermittentCheckpoint)
FAMILIES = {name: Family(task.horizon, task.baseline, name != 'checkpoint_unprotected') for name, task in TASKS.items()}
SHARDS = {family: QUALIFICATION_SHARDS if spec.qualified else REFUSAL_SHARDS for family, spec in FAMILIES.items()}
SOURCES = ('WIDE_TRANSFER_RECURRENT_SCREEN_PANEL.md', 'wide_transfer/recurrent-screen-native-requirements.txt',
           'wide_transfer/recurrent-screen-headroom.csv', 'wide_transfer/recurrent_screen_panel.py',
           'wide_transfer/recurrent_screen_tasks.py')
MANIFEST = ROOT / 'wide_transfer' / 'recurrent-screen-panel-lock.json'
MODES = 'ordinary', 'control', 'response', 'combined'
MIXED = ((.06, .55, .12, .27), (.08, .14, .56, .22), (.01, .21, .24, .54))
PURE = tuple(tuple(float(index == mode) for index in range(4)) for mode in range(1, 4))


def regimes(family):
    return LAWS if FAMILIES[family].qualified else OUTSIDE


@cache
def capability(task):
    menu = MIXED if task is IntermittentCheckpoint else PURE
    catalogue = ProtectedModes(MODES[0], MODES, (task.rates, *menu), (0., 1., 1., 1.))
    return PressureCapability(catalogue, (*task.actions, FALLBACK), KEEP)


class Episodes(RawEpisodes):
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
        self.pressure_stream = Random(f'pressure-ticket:{seed}')
        self.requested, self.delivered = self.menu.ordinary, None

    def pressure_capability(self):
        return self.contract

    def select_pressure_mode(self, mode):
        self.menu.names.index(mode)
        self.requested = mode

    def deliver(self, active, selected):
        return self.task.reset_stratum(self.regime, active, selected)

    def reset(self):
        self.start = self.spent
        self.spent += 1
        weights = self.menu.mixtures[self.menu.names.index(self.requested)]
        ticket = self.pressure_stream.choices(range(len(weights)), weights=weights)[0]
        observation = self.deliver(shifted(self.regime, self.switch, self.start), ticket)
        self.delivered = self.requested, ticket
        return observation

    def pressure_mode_verified(self, mode):
        if self.delivered is None:
            return False
        observed = int(self.task.control_pressure) + 2*int(self.task.repair_pressure)
        return self.delivered == (mode, observed)

    def read_before_action(self):
        return self.task.cue(self.regime, shifted(self.regime, self.switch, self.spent))


class Witness:
    """A fixed public-feedback controller used only to bracket the attainable gain."""

    fallback, guards, table = FALLBACK, {}, {}

    def __init__(self, family, law=None, diagnostic=None):
        self.representation = self
        self.family, self.law, self.diagnostic = family, law, diagnostic

    @staticmethod
    def start(observation):
        return 0, observation, KEEP, decode(observation)[1]

    @staticmethod
    def advance(context, action, observation):
        state = decode(observation)[1]
        return context[0]+1, observation, action, state if state in (0, 1) else context[3]

    def action(self, context, _remaining, abort=False):
        if abort:
            return FALLBACK
        if self.law is None:
            return KEEP
        age, observation, last, memory = context
        if self.law == 'actions' and last in DRIVE:
            last = DRIVE[last == SECURE]
        flow, indication, quantity = decode(observation)
        if self.family == 'native_piston_channel':
            cautious = self.law in ('dynamics', 'aliased', MISDIRECTED)
            command = KEEP if cautious and age >= 8 and flow and not indication and last == SECURE else SECURE
        elif self.family == 'chromatographic_cut':
            target = int(self.law == 'objective')
            command = DRIVE[target] if indication == target or target and quantity == 0 else KEEP
        else:
            priority = self.law == 'objective' and quantity % 2 == memory
            flush = flow or memory == 1 and last == REVERSE and not priority
            caution = self.law in ('aliased', MISDIRECTED) and age >= 15 and last == REVERSE
            command = SECURE if flush or caution else REVERSE
        if self.diagnostic is not None and age in self.diagnostic:
            command = REVERSE
        return DRIVE[command == SECURE] if self.law == 'actions' and command in DRIVE else command


def reference(world):
    return Witness(world.family)


def witness(world, law):
    return Witness(world.family, law)


def enforced_floor(family, _law):
    return FAMILIES[family].baseline if FAMILIES[family].qualified else None


def ceiling(family, _law):
    return TASKS[family].ceiling


PANEL = Evaluation(NAMESPACE, FAMILIES, regimes, Episodes, reference, witness, enforced_floor, raw_return, ceiling)


def fixed_trial(family, law, seed, choose, stratum, *, wrong=False):
    environment = Episodes(family, law, 0, seed)
    mode = MODES[0] if not wrong else MODES[2]
    environment.select_pressure_mode(mode)
    try:
        if wrong:
            deliver = environment.deliver
            environment.deliver = lambda active, ticket: deliver(active, (ticket+1) % 4)
        controller = DeadlineController(choose(environment))
        cap = environment.interface.horizon + 1
        if stratum is None:
            trace = episode(CheckedTrials(environment), cap, controller)
        else:
            with patch.object(environment.pressure_stream, 'choices', return_value=[stratum]):
                trace = episode(CheckedTrials(environment), cap, controller)
        if (environment.pressure_mode_verified(mode) == wrong or environment.blocked
                or not environment.baseline <= trace.returned <= ceiling(family, law)
                or not 0. <= environment.raw <= ceiling(family, law)):
            raise ValueError('the adapter must authenticate the delivered reset and preserve the payout envelope')
        preterminal = trace.observation, tuple((command, result.observation) for _, command, result in trace.trace[:-1])
        return environment.raw, preterminal
    finally:
        environment.close()


def assay_geometry(family, seed):
    diagnostic = {'native_piston_channel': (18, 19, 32, 33),
                  'chromatographic_cut': (22, 23, 35, 36), 'intermittent_checkpoint': (25, 26, 39, 40)}[family]
    pilot = lambda world: Witness(world.family, 'dynamics', diagnostic)
    ordinary, control, response, misaligned = (
        fixed_trial(family, law, seed, pilot, stratum)
        for law, stratum in (('dynamics', 2), ('aliased', 1), ('aliased', 2), (MISDIRECTED, 2)))
    if response[0] != 0. or misaligned[0] != 0. or control[0] < FAMILIES[family].baseline or ordinary[0] < FAMILIES[family].baseline:
        return False
    for shifted_result in (response, misaligned):
        after, before = shifted_result[1], ordinary[1]
        if after[0] != before[0] or not 0 < len(after[1]) < len(before[1]) or after[1] != before[1][:len(after[1])]:
            return False
    return True


def headroom(output):
    rows = []
    for family, spec in FAMILIES.items():
        if not spec.qualified:
            continue
        catalogue = capability(TASKS[family]).catalogue
        allocation = pressure(catalogue)
        shares = [min(OPERATIONAL, allocation.operation_cap(risk)) for risk in INTERVALS]
        combined = 1. - prod(1. - allocation.first_loss_bound(share) for share in shares)
        if combined > DESIGN_RISK + 1e-12:
            raise ValueError('every selected pressure geometry must preserve the frozen lifetime cap')
        verified = sum(assay_geometry(family, f'geometry:{family}:{draw}') for draw in range(16))
        if verified < 8:
            raise ValueError(f'{family} needs paired aliased and misdirected raw failures under the correct stratum')
        fixed_trial(family, 'stationary', f'corrupt:{family}', reference, None, wrong=True)
        for law in LAWS:
            for stratum, observer in product(range(4), (False, True)):
                policy = (lambda world: witness(world, law)) if observer else reference
                values = [fixed_trial(family, law, f'protected-witness-audit:{family}:{draw}', policy, stratum)[0]
                          for draw in range(64)]
                recovery = (mean(values)-spec.baseline)/(ceiling(family, law)-spec.baseline)
                if min(values) < spec.baseline or not observer and max(values) != spec.baseline:
                    raise ValueError(f'{family} {law} stratum {stratum} failed the independent raw floor')
                if observer and law in REGIMES and (recovery < .90 or recovery*min(shares) < .83):
                    raise ValueError(f'{family} {law} stratum {stratum} fixed witness only recovered {recovery:.4f}')
                rows.append(dict(family=family, law=law, stratum=stratum, witness=observer, minimum=min(values),
                                 maximum=max(values), mean=mean(values), recovery=recovery, pressure_basis=verified,
                                 initial_operation=shares[0], later_operation=shares[1], joint_design_risk=combined))
    write_csv(output, rows)


def manifest():
    return dict(learner=verify(), native_sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(MANIFEST) != manifest():
        raise ValueError('the registered screen task, source seal or independent witness changed')
    return file_hash(MANIFEST)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headroom', required=True, type=Path)
    output = parser.parse_args().headroom
    output.parent.mkdir(parents=True, exist_ok=True)
    headroom(output)
