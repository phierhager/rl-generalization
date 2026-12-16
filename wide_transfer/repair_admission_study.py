"""Replay a registered comparison of fixed and metered repair admission."""

import argparse
from importlib import import_module
from itertools import product
import json
from pathlib import Path

from confirmatory.study import file_hash, write_csv, write_json
from online_study.__main__ import compressed_records
from wide_transfer.conditional_repair_study import ARMS as CONTEXT_ARMS, check_context
from wide_transfer.guarded_study import validate_record
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.monitored_composition_transfer import TOTAL
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.recourse_substitute import ARMS as SUBSTITUTE_ARMS
from wide_transfer.recourse_substitute_study import check_substitute, normalized_program
from wide_transfer.repair_admission import ARMS, FIT_STAGES, FULL_RESERVE, MINIMUM_RESERVE
from wide_transfer.repair_admission_evaluation import verdict
from wide_transfer.repair_validation_study import normalized
from wide_transfer.reset_role_evaluation import schedule
from wide_transfer.scope_monitor_study import ARMS as SCOPE_ARMS, check_audit, check_scope, matrix
from wide_transfer.triggered_audit_transfer import CLOCK, PHASES


def check_budget(record, arm, cap):
    budget, repair, alarms = (record[key] for key in ('budget', 'repair', 'alarms'))
    if not alarms:
        if budget is not None or repair is not None:
            raise ValueError('the learner started a repair without withdrawing a policy')
        return
    if budget is None or budget['start'] != alarms[0]['time']:
        raise ValueError('repair admission must use the first alarm and available budget')
    start, finish, status = (budget[key] for key in ('start', 'finish', 'status'))
    reserve = FULL_RESERVE if arm == ARMS[0] else MINIMUM_RESERVE
    admitted = start + reserve * cap <= TOTAL
    if not admitted:
        if repair is not None or budget != dict(start=start, finish=start, status='admission_refused'):
            raise ValueError('repair used interactions without its minimum reserve')
        return
    if not start <= finish <= record['spent'] <= TOTAL:
        raise ValueError('the repair accounting exceeded the paid interaction limit')
    audit, deadline = (budget[key] for key in ('audit_episodes', 'fit_deadline'))
    if type(audit) is not int or not 0 < audit <= CLOCK[1] or TOTAL - audit * cap != deadline:
        raise ValueError('the fixed independent audit reserve changed')
    if status == 'fit_exhausted':
        if (arm == ARMS[0] or repair is not None or budget['stage'] not in FIT_STAGES
                or not finish <= deadline < finish + cap or budget['stage'] == 'selection' and audit != CLOCK[1]):
            raise ValueError('an unfinished protected fit must end between episodes without release')
        return
    if (status != 'complete' or repair is None or (repair['start'], repair['finish']) != (start, finish)
            or audit != CLOCK[1] - repair['selection']['episodes'] or
            not start <= budget['fit_finished'] <= min(finish, deadline)):
        raise ValueError('the completed repair omitted its full independent audit allowance')
    if (repair['proof'] is None) != (repair['candidate'] is None):
        raise ValueError('a completed candidate must receive its full independent audit')


def validate(panel, row, identity):
    family, regime, draw = identity
    seed = f'{panel.namespace}:{family}:{draw}'
    switch, clocks = schedule(seed)
    arms = row['arms']
    if (identity != (row['family'], row['regime'], row['draw']) or row['switch'] != switch
            or tuple(row['clocks']) != clocks or set(arms) != set(ARMS)):
        raise ValueError('the matched cohort or assessment clocks changed')
    spec = panel.families[family]
    if not spec.qualified:
        if any(record != dict(refused=True, spent=0) for record in arms.values()):
            raise ValueError('an unprotected task issued commands')
        return
    first, second = (arms[arm] for arm in ARMS)
    shared = ('initial_time', 'selected', 'initial_proof', 'initial_scope')
    if any(first[key] != second[key] for key in shared) or first['alarms'][:1] != second['alarms'][:1]:
        raise ValueError('the first alarm and initial protected evidence must be paired')
    if first['budget'] is None or first['budget']['status'] == 'complete':
        if first != second:
            raise ValueError('metering changed a trajectory that fit the full original reserve')
    baseline, witness = row['baseline'], row['witness']
    ceiling = panel.ceiling(family, regime)
    if (row['ceiling'] != ceiling or not spec.baseline <= baseline['minimum'] <= baseline['value'] <= ceiling <= 1.
            or not spec.baseline <= witness['minimum'] <= witness['value'] <= ceiling):
        raise ValueError('the registered reference or feasible witness left its payoff bounds')
    for arm, record in arms.items():
        check_budget(record, arm, spec.horizon + 1)
        validate_record(record, baseline, ceiling, spec.horizon, switch, clocks, identity)
        initial = live_at(record['timeline'], record['initial_time'])
        if initial is not None and normalized_program(initial[0]) != (normalized(record['selected']), None):
            raise ValueError('the original lease did not use the common protected proposal')
        for phase in PHASES:
            guarded = record['scores'][phase]['guarded']
            if not 0. <= guarded['substitute'] <= guarded['recourse'] <= 1.:
                raise ValueError('the assessment changed the certified substitute rule')
        check_audit(record['initial_scope'], record['initial_proof'], f'initial:{seed}')
        check_scope(record, SCOPE_ARMS[1])
        repair = record['repair']
        if repair is not None:
            check_context(repair, CONTEXT_ARMS[1], spec)
            active = live_at(record['timeline'], repair['finish'])
            check_substitute(repair, SUBSTITUTE_ARMS[1], spec, identity, active)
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
    write_json(path.with_suffix('.json'), dict(sha256=file_hash(path), lock=seal, rows=len(laws) * len(draws)))


def report(design, source, output):
    seal = design.lock()
    jobs = matrix(design)['include']
    paths = sorted(source.rglob('*.jsonl.gz'))
    expected = {f"{job['family']}-{job['shard']}.jsonl.gz": job for job in jobs}
    if len(paths) != len(expected) or {path.name for path in paths} != set(expected):
        raise ValueError('the comparison requires exactly its registered shards')
    groups = {(family, law): [] for family in design.FAMILIES for law in design.regimes(family)}
    receipts = []
    for path in paths:
        job = expected[path.name]
        family, shard = job['family'], job['shard']
        receipt, records = verified_shard(path, seal)
        identities = set(product((family,), design.regimes(family), design.DRAWS[shard::design.SHARDS[family]]))
        receipts.append(dict(family=family, shard=shard, **receipt))
        for row in records:
            identity = (row['family'], row['regime'], row['draw'])
            if identity not in identities:
                raise ValueError('a draw is duplicated or outside its registered shard')
            validate(design.PANEL, row, identity)
            identities.remove(identity)
            groups[identity[:2]].append(row)
        if identities:
            raise ValueError('a shard omitted registered draws')
    cells = [cell for (family, law), rows in groups.items()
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
