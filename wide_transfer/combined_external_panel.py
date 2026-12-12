"""Register the external tasks selected after the combined learner seal."""

import argparse
from functools import cache
from itertools import product
from math import prod
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer import observable_cycle_study as cycle_reports
from wide_transfer import persistent_event_external_panel as fixtures
from wide_transfer.absolute_lease_audit import ProtectedModes
from wide_transfer.combined_external_evaluation import Evaluation
from wide_transfer.combined_external_study import DRAWS, ENGINEERING, NAMESPACE, QUALIFICATION_SHARDS, REFUSAL_SHARDS
from wide_transfer.combined_external_tasks import JointSupplierOffers, NativeColorDelivery, PeristalticDosing, ROLLER, unpack_delivery
from wide_transfer.envelope_learner import EnvelopeInterface
from wide_transfer.envelope_panel import Family, OUTSIDE
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.lease_retention_gate import PressureCapability
from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.panel import FALLBACK, REGIMES
from wide_transfer.recurrent_failure_budget_development import pressure
from wide_transfer.recurrent_screen_evaluation import DESIGN_RISK, INTERVALS
from wide_transfer.recurrent_screen_panel import Episodes as MeteredEpisodes, MODES
from wide_transfer.scope_monitor_evaluation import LAWS, MISDIRECTED
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE
from wide_transfer.triggered_audit_panel import raw_return
from wide_transfer.verify import ROOT
from wide_transfer.verify_combined_external import verify


NATIVE_FAMILY, PUMP_FAMILY = 'native_color_delivery', 'peristaltic_dosing'
MEMORY_FAMILY, REFUSAL = 'joint_supplier_offers', 'offers_unprotected'
TASKS = {NATIVE_FAMILY: NativeColorDelivery, PUMP_FAMILY: PeristalticDosing,
         MEMORY_FAMILY: JointSupplierOffers, REFUSAL: JointSupplierOffers}
FAMILIES = {family: Family(task.horizon, task.baseline, family != REFUSAL) for family, task in TASKS.items()}
SHARDS = {name: QUALIFICATION_SHARDS if spec.qualified else REFUSAL_SHARDS for name, spec in FAMILIES.items()}
NOMINATIONS = {NATIVE_FAMILY: 'actions', PUMP_FAMILY: 'dynamics', MEMORY_FAMILY: 'objective'}
MIXED = ((.065, .55, .155, .23), (.067, .17, .48, .283), (.013, .21, .18, .597))
SOURCES = ('WIDE_TRANSFER_COMBINED_EXTERNAL_PANEL.md', 'wide_transfer/combined-external-native-requirements.txt',
           'wide_transfer/combined-external-headroom.csv', 'wide_transfer/combined_external_panel.py',
           'wide_transfer/combined_external_tasks.py')
MANIFEST = ROOT/'wide_transfer'/'combined-external-panel-lock.json'


def regimes(family):
    return LAWS if FAMILIES[family].qualified else OUTSIDE


@cache
def capability(task):
    menu = ProtectedModes(MODES[0], MODES, (task.rates, *MIXED), (0., 1., 1., 1.))
    return PressureCapability(menu, (*task.actions, FALLBACK), KEEP)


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
        self.pressure_stream = Random(f'combined-pressure-ticket:{seed}')
        self.requested, self.delivered = self.menu.ordinary, None


class Witness:
    """A fixed law-aware policy with access to the same public readings."""

    fallback, guards, table = FALLBACK, {}, {}

    def __init__(self, family, law=None, diagnostic=()):
        self.family, self.law, self.diagnostic = family, law, diagnostic
        self.representation = self

    def start(self, observation):
        return self.advance((-1, 0, (None, None), KEEP), KEEP, observation)

    def advance(self, context, action, reading):
        age, _, terms, _ = context
        if self.law and self.family in (MEMORY_FAMILY, REFUSAL):
            if reading == JointSupplierOffers.QUERY[0]:
                terms = None, None
            offset = 10*int(self.law == 'observation')
            for index, code in enumerate(JointSupplierOffers.OFFER):
                if reading in (code+offset, code+offset+1):
                    bit = reading-code-offset
                    bit ^= int(index == 1 and self.law in ('dynamics', 'aliased', MISDIRECTED))
                    terms = terms[:index]+(bit,)+terms[index+1:]
        return age+1, reading, terms, action

    def action(self, context, _remaining, abort=False):
        if abort:
            return FALLBACK
        if self.law is None:
            return KEEP
        age, reading, terms, previous = context
        command = KEEP
        if self.family == NATIVE_FAMILY:
            delivered, cargo, place, speed = unpack_delivery(reading, self.law == 'observation')
            if not delivered:
                command = DRIVE[cargo]
            elif self.law == 'objective':
                correction = place+.32*speed
                command = SECURE if correction > .07 else REVERSE if correction < -.07 else KEEP
        elif self.family == PUMP_FAMILY:
            phase = reading//4 - 5*int(self.law == 'observation')
            offset = 3*int(self.law in ('dynamics', 'aliased', MISDIRECTED))
            direction = ROLLER[(phase+offset+1) % len(ROLLER)] * (-1 if self.law == 'objective' else 1)
            command = SECURE if direction < 0 else REVERSE if direction > 0 else KEEP
        else:
            if reading in JointSupplierOffers.QUERY:
                command = FAST
            request = reading-JointSupplierOffers.REQUEST
            if 0 <= request <= 2 and None not in terms:
                command = DRIVE[JointSupplierOffers.grade(terms, request) ^ int(self.law == 'objective')]
        if self.law in ('aliased', MISDIRECTED) and age >= 18 and command == previous == REVERSE:
            command = KEEP
        if age in self.diagnostic:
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


class ExternalEvaluation(Evaluation):
    def aggregate(self, family, law, rows):
        # The inherited reporting code looks up task metadata in its development registry.
        with (patch.object(cycle_reports, 'FAMILIES', self.families),
              patch.multiple(cycle_reports.base, ceiling=self.ceiling, floor=self.enforced_floor)):
            return super().aggregate(family, law, rows)


PANEL = ExternalEvaluation(NAMESPACE, FAMILIES, regimes, Episodes, reference, witness, enforced_floor, raw_return, ceiling,
                           memory_family=MEMORY_FAMILY, nominations=NOMINATIONS)


def memory_fixture():
    age = JointSupplierOffers.commitment
    contexts = {}
    for draw in range(96):
        seed = f'{NAMESPACE}:confirmed-offers:{draw}'
        controller = Witness(MEMORY_FAMILY, 'stationary')
        first = fixtures.fixed_trial(MEMORY_FAMILY, 'stationary', seed, controller, 0)
        initial, trace = first.public
        readings = (initial, *(reading for _, reading in trace))
        if readings[age] != JointSupplierOffers.REQUEST+2:
            continue
        state = controller.start(initial)
        for command, reading in trace[:age]:
            state = controller.advance(state, command, reading)
        chosen = trace[age][0]
        original_action = controller.action

        def changed(context, remaining, abort=False):
            selected = original_action(context, remaining, abort)
            return DRIVE[selected == SECURE] if context[0] == age else selected

        with patch.object(controller, 'action', side_effect=changed):
            incorrect = fixtures.fixed_trial(MEMORY_FAMILY, 'stationary', seed, controller, 0)
        if first.raw <= incorrect.raw:
            raise ValueError('the remembered pair must change the native contract decision')
        for first_step, stop in ((0, 2), (5, 7)):
            def omit(context, remaining, abort=False):
                return KEEP if first_step <= context[0] < stop else original_action(context, remaining, abort)

            with patch.object(controller, 'action', side_effect=omit):
                unobserved = fixtures.fixed_trial(MEMORY_FAMILY, 'stationary', seed, controller, 0)
            if first.raw <= unobserved.raw:
                raise ValueError('both active quotes must contribute to the paired contract')
        contexts.setdefault(readings[age-5:age+1], {})[state[2]] = chosen

    for recent, choices in contexts.items():
        if set(choices) == set(product((0, 1), repeat=2)) and all(
                choices[terms] != choices[terms[:i]+(1-terms[i],)+terms[i+1:]]
                for terms, i in product(choices, range(2))):
            return recent
    raise ValueError('a change to either retained quote must matter under the same six recent readings')


def evidence_rows():
    matched_memory = memory_fixture()
    rows = []
    for family, nominated in NOMINATIONS.items():
        spec = FAMILIES[family]
        design = pressure(capability(TASKS[family]).catalogue)
        shares = tuple(min(OPERATIONAL, design.operation_cap(risk)) for risk in INTERVALS)
        bound = 1. - prod(1. - design.first_loss_bound(share) for share in shares)
        pairs = sum(fixtures.scope_fixture(family, f'{NAMESPACE}:scope:{family}:{draw}') for draw in range(16))
        if bound > DESIGN_RISK+1e-12 or pairs != 16:
            raise ValueError(f'{family} failed protection or matched fault checks on {16-pairs} draws')
        for draw in range(4):
            seed = f'{NAMESPACE}:objective-pair:{family}:{draw}'
            fixed = Witness(family, 'stationary')
            a, b = (fixtures.fixed_trial(family, law, seed, fixed, 0) for law in ('stationary', 'objective'))
            if a.public != b.public:
                raise ValueError('the objective edit must preserve the fixed public trajectory')
        fixtures.fixed_trial(family, 'stationary', f'{NAMESPACE}:ticket:{family}', Witness(family), None, wrong=True)
        for law, stratum in product(LAWS, range(4)):
            controls = [('reference', Witness(family)), ('current_law', Witness(family, law))]
            if law == nominated:
                controls.append(('stationary_incumbent', Witness(family, 'stationary')))
            for kind, actor in controls:
                trials = [fixtures.fixed_trial(family, law, f'{NAMESPACE}:eligibility:{family}:{draw}', actor, stratum)
                          for draw in range(64)]
                values = [trial.raw for trial in trials]
                fraction = (mean(values)-spec.baseline)/(ceiling(family, law)-spec.baseline)
                if min(values) < spec.baseline or kind == 'reference' and max(values) != spec.baseline:
                    raise ValueError(f'{family} {law} {stratum} failed the fixed raw floor')
                if law in REGIMES and kind == 'current_law' and (fraction < .90 or fraction*min(shares) < .83):
                    raise ValueError(f'{family} {law} {stratum} witness gain is only {fraction:.5f}')
                if kind == 'stationary_incumbent' and fraction > .70:
                    raise ValueError(f'{family} has insufficient witness separation under {law}: {fraction:.5f}')
                moves = mean(trial.native_moves for trial in trials)
                if family == NATIVE_FAMILY and law in REGIMES and kind == 'current_law' and moves < 16.:
                    raise ValueError('native headroom requires repeated productive native motion')
                rows.append(dict(family=family, law=law, stratum=stratum, controller=kind,
                                 minimum=min(values), maximum=max(values), mean=mean(values), gain_fraction=fraction,
                                 nominated=law == nominated, initial_operation=shares[0], later_operation=shares[1],
                                 lifetime_design_bound=bound, matched_fault_draws=pairs, mean_native_moves=moves,
                                 matched_memory_readings=matched_memory if family == MEMORY_FAMILY else None))
    return rows


def manifest():
    return dict(learner=verify(), adapter={name: file_hash(ROOT/name) for name in SOURCES})


def lock():
    if read_json(MANIFEST) != manifest():
        raise ValueError('the combined learner or registered external tasks changed')
    return file_hash(MANIFEST)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headroom', required=True, type=Path)
    destination = parser.parse_args().headroom
    destination.parent.mkdir(parents=True, exist_ok=True)
    with patch.multiple(fixtures, Episodes=Episodes, Witness=Witness, ceiling=ceiling, FAMILIES=FAMILIES):
        write_csv(destination, evidence_rows())
