"""Replay the matched substitute experiment on its registered external cohort."""

import argparse
from importlib import import_module
from itertools import product
import json
from pathlib import Path

from confirmatory.study import file_hash, write_csv, write_json
from online_study.__main__ import compressed_records
from wide_transfer.conditional_repair_study import ARMS as CONTEXT_ARMS, check_context
from wide_transfer.guarded_study import validate_record
from wide_transfer.local_repeat_repair import ARMS as RECOURSE_ARMS, select as select_recourse
from wide_transfer.local_repeat_study import check_recourse, normalized_program as normalized_recourse
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.recourse_substitute import ARMS, CHALLENGE_ROUNDS, TARGETED_EPISODES, alternatives, best_substitute, select
from wide_transfer.recourse_substitute_evaluation import verdict
from wide_transfer.repair_validation_study import normalized
from wide_transfer.reset_role_evaluation import schedule
from wide_transfer.scope_monitor_study import ARMS as SCOPE_ARMS, check_audit, check_scope, matrix


def normalized_program(program):
    if program is None or program[1] is None or len(program[1]) == 3:
        return normalized_recourse(program)
    plan, scope = program
    return normalized(plan), (scope[0], scope[1], tuple(scope[2]), scope[3])


def check_substitute(repair, arm, spec, identity, lease):
    screen, trials = repair['screen'], repair['substitution']
    prior = select_recourse(screen, repair['recourse'], RECOURSE_ARMS[1], spec.baseline)
    check_recourse(dict(repair, candidate=prior), RECOURSE_ARMS[1], spec, identity, None)
    considered = alternatives(prior, screen['available'])
    if (trials is None) != (not considered):
        raise ValueError('the substitute screen did not cover the nominated recourse case')
    if trials is not None:
        branches, challenged = trials['returns'], trials['challenged']
        if (tuple(trials['commands']) != considered or len(branches) != len(considered) + 1
                or any(not 0. <= value <= 1. for values in (*branches, challenged) for value in values)
                or type(trials['rejected']) is not int or trials['rejected'] < 0):
            raise ValueError('invalid protected substitution comparison')
        winner = best_substitute(branches, spec.baseline)
        count = len(challenged)
        prefix_spent = trials['targeted_interactions']
        charged = trials['interactions'] - prefix_spent
        attempts = sum(map(len, branches)) + trials['rejected']
        cap = spec.horizon + 1
        if (winner != trials['selected'] or count != (CHALLENGE_ROUNDS if winner is not None else 0)
                or not count <= charged <= count * cap or not attempts <= prefix_spent <= TARGETED_EPISODES * cap):
            raise ValueError('a protected substitution changed its selected comparison or charged budget')
    wanted = normalized_program(select(prior, trials, arm, spec.baseline))
    if normalized_program(repair['candidate']) != wanted or lease is not None and normalized_program(lease[0]) != wanted:
        raise ValueError('the audited substitute was not the released policy')


def validate(panel, row, identity):
    family, regime, draw = identity
    seed = f'{panel.namespace}:{family}:{draw}'
    switch, clocks = schedule(seed)
    arms = row['arms']
    if (identity != (row['family'], row['regime'], row['draw']) or switch != row['switch']
            or clocks != tuple(row['clocks']) or set(arms) != set(ARMS)):
        raise ValueError('the paired cohort or recovery clocks changed')
    spec = panel.families[family]
    if not spec.qualified:
        if any(outcome != dict(refused=True, spent=0) for outcome in arms.values()):
            raise ValueError('an unprotected control issued commands')
        return
    original = arms[ARMS[0]]
    first_repair = original['repair']
    baseline, witness = row['baseline'], row['witness']
    ceiling = panel.ceiling(family, regime)
    if (row['ceiling'] != ceiling or not spec.baseline <= baseline['minimum'] <= baseline['value'] <= ceiling <= 1.
            or not spec.baseline <= witness['minimum'] <= witness['value'] <= ceiling):
        raise ValueError('the declared reference and witness ranges changed')
    for arm, record in arms.items():
        repair = record['repair']
        if (any(record[key] != original[key] for key in ('initial_time', 'selected', 'initial_proof', 'initial_scope'))
                or record['alarms'][:1] != original['alarms'][:1] or (repair is None) != (first_repair is None)):
            raise ValueError('the arms used different evidence before withdrawal')
        validate_record(record, baseline, ceiling, spec.horizon, switch, clocks, identity)
        initial = live_at(record['timeline'], record['initial_time'])
        if initial is not None and normalized_program(initial[0]) != (normalized(record['selected']), None):
            raise ValueError('the initial lease did not use the common discovery result')
        for phase in ('sampled', 'final'):
            guarded = record['scores'][phase]['guarded']
            if not 0. <= guarded['substitute'] <= guarded['recourse'] <= 1. or arm == ARMS[0] and guarded['substitute'] != 0.:
                raise ValueError('the recorded substitution usage did not match the registered arm')
        check_audit(record['initial_scope'], record['initial_proof'], f'initial:{seed}')
        check_scope(record, SCOPE_ARMS[1])
        if repair is not None:
            if any(repair[key] != first_repair[key] for key in ('start', 'selection', 'primary', 'context', 'screen', 'recourse', 'substitution')):
                raise ValueError('the arms must use exactly the same protected evidence')
            check_context(repair, CONTEXT_ARMS[1], spec)
            active = live_at(record['timeline'], repair['finish'])
            check_substitute(repair, arm, spec, identity, active)
            check_audit(repair['scope_audit'], repair['proof'], f'repair:{seed}')


def generate(design, family, shard, output, engineering):
    seal = design.lock()
    partitions = design.SHARDS[family]
    if not 0 <= shard < partitions:
        raise ValueError('the shard is outside the registered partition')
    draws = (design.ENGINEERING,) if engineering else design.DRAWS[shard::partitions]
    laws = design.regimes(family)
    output.mkdir(parents=True, exist_ok=True)
    path = output / f'{family}-{shard}.jsonl.gz'
    with compressed_records(path) as save:
        for identity in product((family,), laws, draws):
            row = design.PANEL.case(*identity)
            validate(design.PANEL, row, identity)
            save(row)
    write_json(path.with_suffix('.json'), dict(lock=seal, rows=len(draws) * len(laws), sha256=file_hash(path)))


def report(design, source, output):
    seal = design.lock()
    prescribed = {f"{job['family']}-{job['shard']}.jsonl.gz": job for job in matrix(design)['include']}
    paths = sorted(source.rglob('*.jsonl.gz'))
    if len(paths) != len(prescribed) or {path.name for path in paths} != set(prescribed):
        raise ValueError('the report requires every original qualification shard exactly once')
    grouped = {(family, law): [] for family in design.SHARDS for law in design.regimes(family)}
    receipts = []
    for path in paths:
        family, shard = (prescribed[path.name][key] for key in ('family', 'shard'))
        receipt, rows = verified_shard(path, seal)
        expected = set(product((family,), design.regimes(family), design.DRAWS[shard::design.SHARDS[family]]))
        for row in rows:
            identity = row['family'], row['regime'], row['draw']
            if identity not in expected:
                raise ValueError(f'an unexpected substitute outcome appeared on {identity}')
            expected.remove(identity)
            validate(design.PANEL, row, identity)
            grouped[identity[:2]].append(row)
        if expected:
            raise ValueError(f'missing registered outcomes in {path.name}')
        receipts.append(dict(file=path.name, **receipt))
    cells = [cell for (family, law), rows in grouped.items()
             for cell in design.PANEL.aggregate(family, law, sorted(rows, key=lambda row: row['draw']))]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'cells.csv', cells)
    write_csv(output / 'source-receipts.csv', receipts)
    write_json(output / 'verdict.json', verdict(cells))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registration', required=True)
    operations = parser.add_subparsers(dest='operation', required=True)
    operations.add_parser('matrix')
    generator = operations.add_parser('generate')
    generator.add_argument('--family', required=True)
    generator.add_argument('--shard', required=True, type=int)
    generator.add_argument('--engineering', action='store_true')
    generator.add_argument('--output', required=True, type=Path)
    reporter = operations.add_parser('report')
    reporter.add_argument('--source', required=True, type=Path)
    reporter.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    registration = import_module(args.registration)
    if args.operation == 'matrix':
        print(json.dumps(matrix(registration)))
    elif args.operation == 'generate':
        generate(registration, args.family, args.shard, args.output, args.engineering)
    else:
        report(registration, args.source, args.output)
