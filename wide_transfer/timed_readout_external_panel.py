"""Register three mechanisms selected after the hosted timed-readout seal."""

import argparse
from itertools import product
from math import prod
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer import combined_external_panel as protected
from wide_transfer import persistent_event_external_panel as fixtures
from wide_transfer.envelope_panel import Family, OUTSIDE
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.panel import FALLBACK, REGIMES
from wide_transfer.recurrent_failure_budget_development import pressure
from wide_transfer.recurrent_screen_evaluation import DESIGN_RISK, INTERVALS
from wide_transfer.scope_monitor_evaluation import LAWS, MISDIRECTED
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE
from wide_transfer.timed_readout_external_evaluation import Evaluation
from wide_transfer.timed_readout_external_study import DRAWS, ENGINEERING, NAMESPACE, QUALIFICATION_SHARDS, REFUSAL_SHARDS
from wide_transfer.timed_readout_external_tasks import ConditionalInspection, MembraneSeparation, NativeAntScout
from wide_transfer.triggered_audit_panel import raw_return
from wide_transfer.verify import ROOT
from wide_transfer.verify_timed_readout_external import verify


NATIVE, MEMBRANE, MEMORY_FAMILY, REFUSAL = 'native_ant_scout', 'membrane_separation', 'conditional_inspection', 'inspection_unprotected'
TASKS = {NATIVE: NativeAntScout, MEMBRANE: MembraneSeparation, MEMORY_FAMILY: ConditionalInspection, REFUSAL: ConditionalInspection}
FAMILIES = {family: Family(task.horizon, task.baseline, family != REFUSAL) for family, task in TASKS.items()}
SHARDS = {family: QUALIFICATION_SHARDS if spec.qualified else REFUSAL_SHARDS for family, spec in FAMILIES.items()}
NOMINATIONS = {NATIVE: 'actions', MEMBRANE: 'dynamics', MEMORY_FAMILY: 'objective'}
SOURCES = ('WIDE_TRANSFER_TIMED_READOUT_EXTERNAL_PANEL.md', 'wide_transfer/timed_readout_external_tasks.py',
           'wide_transfer/timed_readout_external_panel.py', 'wide_transfer/timed-readout-external-headroom.csv',
           'wide_transfer/timed-readout-external-native-requirements.txt')
MANIFEST = ROOT/'wide_transfer'/'timed-readout-external-panel-lock.json'


def regimes(family):
    return LAWS if FAMILIES[family].qualified else OUTSIDE


class Episodes(protected.Episodes):
    def __init__(self, family, law, switch, seed):
        with patch.multiple(protected, FAMILIES=FAMILIES, TASKS=TASKS):
            super().__init__(family, law, switch, seed)


class Witness:
    """Use the tested law and the same public readout transitions as the learner."""

    fallback, guards, table = FALLBACK, {}, {}

    def __init__(self, family, law=None, diagnostic=(), *, omitted=None, fixed_analyzer=None):
        self.family, self.law, self.diagnostic = family, law, diagnostic
        self.omitted, self.fixed_analyzer = omitted, fixed_analyzer
        self.representation = self

    def start(self, observation):
        return self.advance((-1, 0, (None, None), KEEP), KEEP, observation)

    def advance(self, state, action, reading):
        age, _, seen, _ = state
        age += 1
        task = TASKS[self.family]
        if age % task.width_steps == 0:
            seen = (None, None)
        if self.family == NATIVE and task.READOUT <= reading <= task.READOUT+1:
            seen = (reading-task.READOUT) ^ int(self.law == 'observation'), None
        elif self.family == MEMBRANE:
            for role, offset in enumerate(task.READOUTS):
                if offset <= reading <= offset+18:
                    level = reading-offset
                    if self.law == 'observation':
                        level = 18-level
                    seen = seen[:role]+(int(level > 4),)+seen[role+1:]
        elif self.family == MEMORY_FAMILY or self.family == REFUSAL:
            if task.KEY <= reading <= task.KEY+1:
                seen = (reading-task.KEY) ^ int(self.law == 'observation'), seen[1]
            elif task.RESULT <= reading <= task.RESULT+1:
                seen = seen[0], reading-task.RESULT
        return age, reading, seen, action

    def action(self, state, _remaining, abort=False):
        if abort:
            return FALLBACK
        if self.law is None:
            return KEEP
        age, reading, seen, previous = state
        task = TASKS[self.family]
        dynamic = self.law in ('dynamics', 'aliased', MISDIRECTED)
        edited_objective = int(self.law == 'objective')
        command = KEEP
        if self.family == NATIVE:
            if reading == task.PROBE and self.omitted != 0:
                command = FAST
            elif reading == task.COMMIT and seen[0] is not None:
                command = DRIVE[1 ^ seen[0] ^ edited_objective]
        elif self.family == MEMBRANE:
            if reading in task.PROBES and self.omitted != task.PROBES.index(reading):
                command = FAST
            elif reading == task.COMMIT and None not in seen:
                command = DRIVE[seen[0] ^ seen[1] ^ int(dynamic) ^ edited_objective]
        else:
            if reading == task.PROBE and self.omitted != 0:
                command = FAST
            elif reading == task.ANALYZE and seen[0] is not None and self.omitted != 1:
                analyzer = (seen[0] ^ int(dynamic)) if self.fixed_analyzer is None else self.fixed_analyzer
                command = DRIVE[analyzer]
            elif reading == task.COMMIT and None not in seen:
                command = DRIVE[seen[0] ^ seen[1] ^ edited_objective]
        if self.law == 'actions' and command in DRIVE:
            command = DRIVE[command == SECURE]
        if self.law in ('aliased', MISDIRECTED) and age >= 18 and command == previous == REVERSE:
            command = KEEP
        return REVERSE if age in self.diagnostic else command


def reference(world):
    return Witness(world.family)


def witness(world, law):
    return Witness(world.family, law)


def floor(family, _law):
    return FAMILIES[family].baseline if FAMILIES[family].qualified else None


def ceiling(family, _law):
    return TASKS[family].ceiling


PANEL = Evaluation(NAMESPACE, FAMILIES, regimes, Episodes, reference, witness, floor, raw_return, ceiling,
                   memory_family=MEMORY_FAMILY, nominations=NOMINATIONS)


def stage_evidence():
    omissions, fixed_gains = {}, []
    for family, roles in ((NATIVE, 1), (MEMBRANE, 2), (MEMORY_FAMILY, 2)):
        options = {}
        losses = 0
        for draw in range(64):
            seed = f'{NAMESPACE}:role-witness:{family}:{draw}'
            actor = Witness(family, 'stationary')
            selected = fixtures.fixed_trial(family, 'stationary', seed, actor, 0)
            initial, trace = selected.public
            values = (initial, *(observation for _, observation in trace))
            context = actor.start(initial)
            for action, observed in trace[:TASKS[family].decision]:
                context = actor.advance(context, action, observed)
            age, _, pair, _ = context
            options.setdefault(values[age-5:age+1], {})[pair] = trace[age][0]
            losses += sum(fixtures.fixed_trial(family, 'stationary', seed, Witness(family, 'stationary', omitted=role), 0).raw
                          < selected.raw for role in range(roles))
            if family == MEMORY_FAMILY:
                fixed_gains.extend((fixtures.fixed_trial(family, 'stationary', seed,
                    Witness(family, 'stationary', fixed_analyzer=choice), 0).raw-TASKS[family].baseline)/TASKS[family].width
                    for choice in (0, 1))
        if losses != 64*roles:
            raise ValueError(f'{family} must lose gain when a required readout is omitted')
        for role in range(roles):
            distinction = any(len({commands[pair] for pair in commands if pair[1-role] == value}) > 1
                              for commands in options.values() for value in {pair[1-role] for pair in commands})
            if not distinction:
                raise ValueError(f'{family} must show that reading {role} can change a matched decision')
        omissions[family] = losses
    if mean(fixed_gains) > .79:
        raise ValueError('holding the analyzer fixed must materially limit inspection gain')
    return omissions, mean(fixed_gains)


def evidence_rows():
    omissions, fixed_gain = stage_evidence()
    rows = []
    for family, nominated in NOMINATIONS.items():
        spec = FAMILIES[family]
        design = pressure(protected.capability(TASKS[family]).catalogue)
        shares = tuple(min(OPERATIONAL, design.operation_cap(allowance)) for allowance in INTERVALS)
        bound = 1.-prod(1.-design.first_loss_bound(share) for share in shares)
        paired = sum(fixtures.scope_fixture(family, f'{NAMESPACE}:protected-fault:{family}:{draw}') for draw in range(16))
        if bound > DESIGN_RISK+1e-12 or paired != 16:
            raise ValueError(f'{family} failed the lifetime or matched fault validation')
        for draw in range(4):
            seed = f'{NAMESPACE}:objective-pair:{family}:{draw}'
            original, changed = [fixtures.fixed_trial(family, law, seed, Witness(family, 'stationary'), 0)
                                 for law in ('stationary', 'objective')]
            if original.public != changed.public:
                raise ValueError('fixed commands must preserve public evidence under the changed objective')
        fixtures.fixed_trial(family, 'stationary', f'{NAMESPACE}:ticket:{family}', Witness(family), None, wrong=True)
        for law, stratum in product(LAWS, range(4)):
            controllers = [('reference', Witness(family)), ('current_law', Witness(family, law))]
            if law == nominated:
                controllers.append(('stationary_incumbent', Witness(family, 'stationary')))
            for label, actor in controllers:
                trials = [fixtures.fixed_trial(family, law, f'{NAMESPACE}:eligibility:{family}:{draw}', actor, stratum)
                          for draw in range(64)]
                values = [trial.raw for trial in trials]
                fraction = (mean(values)-spec.baseline)/(ceiling(family, law)-spec.baseline)
                moves = mean(trial.native_moves for trial in trials)
                if min(values) < spec.baseline or label == 'reference' and max(values) != spec.baseline:
                    raise ValueError(f'{family} violated the registered reference floor')
                if label == 'current_law' and law in REGIMES:
                    if fraction < .90 or fraction*min(shares) < .83:
                        raise ValueError(f'{family} {law} has insufficient plan-adjusted witness gain {fraction:.5f}')
                    if family == NATIVE and moves < 16:
                        raise ValueError('native eligibility requires productive simulated displacement')
                if label == 'stationary_incumbent' and fraction > .70:
                    raise ValueError(f'{family} {law} leaves too much stationary witness gain {fraction:.5f}')
                rows.append(dict(family=family, law=law, stratum=stratum, controller=label, minimum=min(values),
                                 mean=mean(values), maximum=max(values), gain_fraction=fraction, native_moves=moves,
                                 nominated=law == nominated, initial_operation=shares[0], later_operation=shares[1],
                                 lifetime_design_bound=bound, matched_fault_draws=paired, paired_readout_omissions=omissions[family],
                                 fixed_analyzer_gain=fixed_gain if family == MEMORY_FAMILY else None))
    return rows


def manifest():
    import gymnasium

    ant_asset = Path(gymnasium.__file__).parent/'envs'/'mujoco'/'assets'/'ant.xml'
    return dict(learner=verify(), native_asset=file_hash(ant_asset), adapter={name: file_hash(ROOT/name) for name in SOURCES})


def lock():
    if read_json(MANIFEST) != manifest():
        raise ValueError('the sealed readout learner or its external tasks changed')
    return file_hash(MANIFEST)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headroom', required=True, type=Path)
    path = parser.parse_args().headroom
    path.parent.mkdir(parents=True, exist_ok=True)
    with patch.multiple(fixtures, Episodes=Episodes, Witness=Witness, ceiling=ceiling, FAMILIES=FAMILIES):
        write_csv(path, evidence_rows())
