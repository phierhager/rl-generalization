"""Test a public, law-blind witness bank as a control for selection and renewal."""

import argparse
from dataclasses import dataclass
from functools import cache
from itertools import product
import json
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import file_hash, read_csv, read_json, write_csv, write_json
from online_split_audit import lower_mean
from online_study.learning import Controller, Representation
from wide_transfer import checked_progress_panel as panel
from wide_transfer.checked_progress_live import ABSOLUTE_AUDIT
from wide_transfer.continual_evaluation import EARLY, RECOVERY
from wide_transfer.core import episode, select
from wide_transfer.envelope_audit_development import normalized_audit
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.live_response_evaluation import ASSESSMENT_RESETS
from wide_transfer.live_response_learner import ATTEMPT_OFFSET, deploy
from wide_transfer.oracle_bracket import compare
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.panel import REGIMES
from wide_transfer.public_readout_development import PublicVector, expose_public
from wide_transfer.study import ALPHA_GAIN, ALPHA_HARM, ticket_at, upper_binomial
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.verify import ROOT


SCREEN = 1024
ARMS = ('witness_known_law', 'witness_blind_screen')
DRAWS = range(1074100, 1074292)
SHARDS = 16
ORACLE = ROOT / 'wide_transfer' / 'checked-progress-collateral-oracle.csv'
MANIFEST = ROOT / 'wide_transfer' / 'witness-bank-control-lock.json'
SOURCES = (
    '.github/workflows/wide-transfer-witness-bank-control.yml',
    'WIDE_TRANSFER_WITNESS_BANK_CONTROL.md',
    'wide_transfer/checked-progress-collateral-oracle.csv',
    'wide_transfer/checked-progress-native-requirements.txt',
    'wide_transfer/witness_bank_control.py',
)


@dataclass
class Readout:
    horizon: int
    public: np.ndarray


@dataclass(eq=False)
class History:
    readout: Readout
    witness: object
    command: int | None = None


class PublicSupport:
    def __contains__(self, history):
        return isinstance(history, History)


class WitnessHistory:
    def __init__(self, family, assumed_law):
        self.family, self.assumed_law = family, assumed_law

    def public(self, observation):
        values = observation.public[:len(observation.public) // 2]
        return values.astype(int) if self.family == 'open_spiel_othello' else values

    def start(self, observation):
        if not isinstance(observation, PublicVector):
            raise ValueError('the witness needs the numerical public readout')
        source = Readout(panel.FAMILIES[self.family].horizon, self.public(observation))
        return History(source, panel.WITNESSES[self.family](source, self.assumed_law))

    def advance(self, history, _command, observation):
        if isinstance(observation, PublicVector):
            history.readout.public = self.public(observation)
            history.command = None
        return history


class WitnessPolicy:
    def __init__(self, family, assumed_law, fallback):
        self.family, self.assumed_law = family, assumed_law
        self.representation = WitnessHistory(family, assumed_law)
        self.fallback = fallback
        self.guards = {}
        self.table = PublicSupport()

    def action(self, context, remaining, abort=False):
        if abort:
            return self.fallback
        if context.command is None:
            context.command = int(context.witness.action())
        return context.command


def candidate_bank(family, interface):
    return {assumption: DeadlineController(WitnessPolicy(family, assumption, interface.fallback))
            for assumption in panel.regimes(family)}


@cache
def score(family, regime, seed, assumed):
    spec = panel.FAMILIES[family]
    if assumed is None:
        return spec.baseline
    source = expose_public(panel.NativeEpisodes(family, regime, 0, seed))
    try:
        world = CheckedTrials(source)
        policy = candidate_bank(family, source.interface)[assumed]
        cap = source.interface.horizon + 1
        payouts = [episode(world, world.spent + cap, policy).returned for _ in range(ASSESSMENT_RESETS)]
        if source.blocked:
            raise ValueError('a witness replay used a command outside the catalogue')
        return mean(payouts)
    finally:
        source.close()


def case(family, regime, seed, arm):
    source = expose_public(panel.NativeEpisodes(family, regime, 0, f'training:{seed}'))
    try:
        observer = PayoffObserver(source)
        world = CheckedTrials(source)
        reference = Controller(Representation(), world.interface.fallback)
        bank = candidate_bank(family, world.interface)
        name = regime
        if arm == 'witness_blind_screen':
            name, _ = select(world, bank, SCREEN)
        policy = bank[name]
        audited = normalized_audit(source, policy, reference, world.spent + ABSOLUTE_AUDIT, ATTEMPT_OFFSET + 1, 0.)
        elapsed = world.spent
        record = dict(tickets=[], alarms=[], cycles=[])
        total = RECOVERY + BUDGET.lease
        if audited['bound'] > 0:
            deploy(world, policy, audited, name, record, total, None, ATTEMPT_OFFSET + 1)
        while world.spent < total:
            episode(world, total, reference)
        released = record['tickets']
        paid = sum(item.reward < observer.floor for item in observer.paid)
        if source.blocked or world.spent != total:
            raise ValueError('the witness bank control exceeded its action or interaction budget')
    finally:
        source.close()
    time = Random(f'clock:{seed}').randint(EARLY, RECOVERY)
    clock, final = ticket_at(released, time), ticket_at(released, RECOVERY)
    clock_value = score(family, regime, f'assessment:{seed}', clock)
    final_value = score(family, regime, f'assessment:{seed}', final)
    certified = audited['bound'] > 0
    return dict(arm=arm, name=name, certified=certified, audit_end=elapsed,
                clock_return=clock_value, final_return=final_value, alarms=len(record['alarms']),
                clock_live=clock is not None, final_live=final is not None,
                clock_pending=certified and time < elapsed, final_pending=certified and RECOVERY < elapsed,
                paid_losses=paid)


def choices(family, regime, draw):
    seed = f'witness-bank-control:{family}:{draw}'
    attainable = score(family, regime, f'assessment:{seed}', regime)
    for arm in ARMS:
        yield dict(family=family, regime=regime, draw=draw, feasible=attainable, **case(family, regime, seed, arm))


def worker(family, shard, output):
    if not 0 <= shard < SHARDS:
        raise ValueError('the worker is outside the prospective split')
    seal = lock()
    output.mkdir(parents=True, exist_ok=True)
    table = output / f'{family}-{shard}.csv'
    rows = [row for draw, regime in product(DRAWS[shard::SHARDS], panel.regimes(family))
            for row in choices(family, regime, draw)]
    write_csv(table, rows)
    write_json(table.with_suffix('.json'), dict(lock=seal, rows=len(rows), sha256=file_hash(table)))


def publish(source, output):
    seal = lock()
    cases = {(family, mode, arm): {} for family in panel.WITNESSES for mode in panel.regimes(family) for arm in ARMS}
    for family in panel.WITNESSES:
        for shard in range(SHARDS):
            table, = source.rglob(f'{family}-{shard}.csv')
            rows = read_csv(table)
            expected = {(draw, mode, arm) for draw, mode, arm
                        in product(DRAWS[shard::SHARDS], panel.regimes(family), ARMS)}
            if read_json(table.with_suffix('.json')) != dict(lock=seal, rows=len(expected), sha256=file_hash(table)):
                raise ValueError(f'wrong source receipt for {table.name}')
            for row in rows:
                draw, mode, arm = int(row['draw']), row['regime'], row['arm']
                if row['family'] != family or (draw, mode, arm) not in expected:
                    raise ValueError(f'unregistered identity in {table.name}')
                expected.remove((draw, mode, arm))
                cases[family, mode, arm][draw] = row
            if expected:
                raise ValueError(f'{table.name} did not include all of its registered trials')
    uppers = {row['regime']: float(row['oracle_payout_upper']) for row in read_csv(ORACLE)
              if row['information'] == 'previous_regime'}
    gain_tail = ALPHA_GAIN / (3 * 2 * len(cases))
    harm_tail = ALPHA_HARM / (3 * len(cases))
    output.mkdir(parents=True, exist_ok=True)
    cells = []
    for (family, mode, arm), by_draw in cases.items():
        baseline = panel.FAMILIES[family].baseline
        width = 1 - baseline
        test = [by_draw[draw] for draw in DRAWS]
        losses = [int(row['paid_losses']) > 0 for row in test]
        feasible = [float(row['feasible']) for row in test]
        upper = uppers[mode] if family == 'latent_collateral_allocation' else 1.
        raw_upper = [1.] * len(test)
        for clock in ('clock', 'final'):
            values = [float(row[f'{clock}_return']) for row in test]
            live = [row[f'{clock}_live'] == 'True' for row in test]
            if any(row != baseline for row, released in zip(values, live, strict=True) if not released):
                raise ValueError('an unreleased witness outcome differs from retreat')
            witness = compare(values, feasible, raw_upper, baseline, .8, gain_tail)
            alternate = compare(values, [baseline] * len(test), [upper] * len(test), baseline, .8, gain_tail)
            delta = [value - baseline - .8 * (target - baseline) for value, target in zip(values, feasible, strict=True)]
            low_delta = 1.8 * width * lower_mean([(.8 * width + x) / (1.8 * width) for x in delta], gain_tail) - .8 * width
            paid_upper = upper_binomial(sum(losses), len(test), harm_tail)
            count = sum(live)
            pending = sum(row[f'{clock}_pending'] == 'True' for row in test)
            certified = sum(row['certified'] == 'True' for row in test)
            conditional = upper_binomial(sum(paid and active for paid, active in zip(losses, live, strict=True)), count, harm_tail) if count else None
            cells.append(dict(family=family, regime=mode, arm=arm, checkpoint=clock, draws=len(test),
                              certified=certified, available=count, pending=pending, withdrawn=certified - count - pending,
                              payout=mean(values),
                              mean_audit_end=mean(int(row['audit_end']) for row in test),
                              selected_current_law=sum(row['name'] == mode for row in test),
                              alarm_draws=sum(int(row['alarms']) > 0 for row in test),
                              feasible_witness=mean(feasible), witness_margin_lower=low_delta,
                              witness_80_pass=low_delta >= 0 and witness.feasible_gain_lower > 0,
                              oracle_80_pass=alternate.target_margin_lower >= 0 and witness.feasible_gain_lower > 0,
                              oracle_80_shortfall=witness.shortfall, paid_losses=sum(losses), paid_harm_upper=paid_upper,
                              conditional_paid_upper=conditional, passed_harm=conditional is not None and max(paid_upper, conditional) <= .05))
    write_csv(output / 'cells.csv', cells)
    passed = {}
    for arm in ARMS:
        arm_rows = [row for row in cells if row['arm'] == arm]
        counts = {family: sum(row['witness_80_pass'] and row['passed_harm'] for row in arm_rows if row['family'] == family)
                  for family in panel.WITNESSES}
        passed[arm] = dict(joint_witness_80=sum(counts.values()), per_family=counts,
                           families_all_laws=sum(count == 2 * len(panel.regimes(family)) for family, count in counts.items()),
                           oracle_80=sum(row['oracle_80_pass'] and row['passed_harm'] for row in arm_rows))
    write_json(output / 'verdict.json', dict(draws=len(DRAWS), cells=len(cells), arms=passed,
                                            blind_bank_pass=passed[ARMS[1]]['families_all_laws'] >= 2))


def manifest():
    return dict(preselection=panel.lock(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(MANIFEST) != manifest():
        raise ValueError('the supplied-bank comparison differs from its frozen source')
    return file_hash(MANIFEST)


def bridge():
    seed = 'witness-readout-bridge-engineering'
    for family in panel.WITNESSES:
        for regime in panel.regimes(family):
            original = mean(panel.feasible_values(family, regime, seed, ASSESSMENT_RESETS))
            if original != score(family, regime, seed, regime):
                raise ValueError(f'the public bridge changed witness returns for {family}/{regime}')
    print('All 15 public witness bridges reproduced the original assessment')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='operation', required=True)
    actions.add_parser('matrix')
    actions.add_parser('bridge')
    pilot = actions.add_parser('engineering')
    pilot.add_argument('--family', choices=tuple(panel.WITNESSES), required=True)
    pilot.add_argument('--regime', choices=REGIMES, required=True)
    partition = actions.add_parser('worker')
    partition.add_argument('--family', choices=tuple(panel.WITNESSES), required=True)
    partition.add_argument('--shard', required=True, type=int)
    partition.add_argument('--output', required=True, type=Path)
    report = actions.add_parser('summarize')
    report.add_argument('--source', required=True, type=Path)
    report.add_argument('--output', required=True, type=Path)
    settings = vars(parser.parse_args())
    operation = settings.pop('operation')
    if operation == 'engineering':
        for arm in ARMS:
            print(case(**settings, seed=f'candidate-bank-engineer:{settings["family"]}:e2', arm=arm), flush=True)
    elif operation == 'worker':
        worker(**settings)
    elif operation == 'matrix':
        lock()
        print(json.dumps(dict(include=[dict(family=family, shard=shard)
                                       for family, shard in product(panel.WITNESSES, range(SHARDS))])))
    elif operation == 'bridge':
        lock()
        bridge()
    else:
        publish(**settings)
