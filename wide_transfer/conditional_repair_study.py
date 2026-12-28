"""Generate and verify the held-out protected policy-repair comparison."""

import argparse
from importlib import import_module
from itertools import product
import json
from pathlib import Path

from confirmatory.study import file_hash, write_csv, write_json
from online_study.__main__ import compressed_records
from wide_transfer.conditional_repair import CONTEXT_GAIN, MIN_CONTEXT_TRIALS, PROBE_EQUIVALENTS, SCREEN_MARGIN, SCREEN_ROUNDS_EXTRA, edit
from wide_transfer.conditional_repair_evaluation import verdict
from wide_transfer.conditional_repair_transfer import ARMS
from wide_transfer.guarded_study import validate_record
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.repair_validation_study import normalized
from wide_transfer.reset_role_evaluation import schedule
from wide_transfer.scope_monitor_study import ARMS as SCOPE_ARMS, check_audit, check_repair, check_scope, matrix


def check_context(repair, arm, spec):
    record = repair['context']
    original, proposal = (normalized(record[key]) for key in ('original', 'contrasted'))
    probes = record['probes']
    cap = spec.horizon + 1
    if (len(probes) > 3 or len({probe['age'] for probe in probes}) != len(probes)
            or original is None and probes):
        raise ValueError('the targets exceed the registered intervention slots')
    cost = 0
    for probe in probes:
        sizes, values = probe['samples'], probe['means']
        if (not 0 <= probe['age'] < spec.horizon or len(sizes) != 2 or len(values) != 2
                or any(type(n) is not int or n < 0 for n in sizes)
                or probe['attempts'] != sum(sizes) + probe['stopped'] or probe['stopped'] < 0
                or not probe['attempts'] <= probe['interactions'] <= (PROBE_EQUIVALENTS // len(probes)) * cap
                or any((value is None) != (n == 0) or value is not None and not 0. <= value <= 1.
                       for n, value in zip(sizes, values, strict=True))
                or (probe['challenger_min'] is None) != (sizes[1] == 0)
                or (probe['challenger_min'] is not None and not 0. <= probe['challenger_min'] <= values[1])):
            raise ValueError('an observed conditional probe exceeded its allocated comparison')
        supported = (min(sizes) >= MIN_CONTEXT_TRIALS and probe['challenger_min'] >= spec.baseline
                     and values[1] - values[0] > CONTEXT_GAIN)
        if supported != probe['supported']:
            raise ValueError('the sampled context did not support the selected command')
        cost += probe['interactions']
    if proposal != (edit(original, probes) if original is not None else None):
        raise ValueError('the conditional contestant changed a decision without measured support')
    screen = record['screen']
    if (screen is None) != (proposal == original):
        raise ValueError('a revised repair must have a separate whole-policy screen')
    if screen is None:
        if record['interactions'] != cost:
            raise ValueError('the repair used time outside its declared probes')
    else:
        if (not 2 * SCREEN_ROUNDS_EXTRA <= record['interactions'] - cost <= 2 * SCREEN_ROUNDS_EXTRA * cap
                or not 0. <= screen['challenger_min'] <= screen['challenger'] <= 1. or not 0. <= screen['incumbent'] <= 1.
                or screen['accepted'] != (screen['challenger_min'] >= spec.baseline
                                           and screen['challenger'] - screen['incumbent'] >= SCREEN_MARGIN)):
            raise ValueError('the independent complete policy screen did not match the registered rule')
    promoted = bool(arm == ARMS[1] and screen and screen['accepted'])
    if record['promoted'] != promoted or normalized(repair['primary']) != (proposal if promoted else original):
        raise ValueError('the repair arm selected an unauthorized policy')


def validate(panel, row, identity):
    family, regime, draw = identity
    seed = f'{panel.namespace}:{family}:{draw}'
    switch, clocks = schedule(seed)
    arms = row['arms']
    if (identity != (row['family'], row['regime'], row['draw']) or switch != row['switch']
            or clocks != tuple(row['clocks']) or set(arms) != set(ARMS)):
        raise ValueError('the held-out identity or clocks changed')
    spec = panel.families[family]
    if not spec.qualified:
        if any(record != dict(refused=True, spent=0) for record in arms.values()):
            raise ValueError('an unprotected branch issued a command')
        return
    first, second = (arms[arm] for arm in ARMS)
    if (any(first[k] != second[k] for k in ('initial_proof', 'initial_scope', 'initial_time', 'selected'))
            or first['alarms'][:1] != second['alarms'][:1] or (first['repair'] is None) != (second['repair'] is None)):
        raise ValueError('paired arms must agree through withdrawal before conditional repair')
    if first['repair'] is not None:
        old, new = first['repair']['context'], second['repair']['context']
        if any(old[key] != new[key] for key in old if key != 'promoted') or first['repair']['selection'] != second['repair']['selection']:
            raise ValueError('the conditional decision must use the same complete probe and screen evidence')
    baseline, witness = row['baseline'], row['witness']
    ceiling = panel.ceiling(family, regime)
    if (row['ceiling'] != ceiling or not spec.baseline <= baseline['minimum'] <= baseline['value'] <= ceiling <= 1.
            or not spec.baseline <= witness['minimum'] <= witness['value'] <= ceiling):
        raise ValueError('the declared reference and oracle boundaries must hold')
    for arm, record in arms.items():
        validate_record(record, baseline, ceiling, spec.horizon, switch, clocks, identity)
        check_audit(record['initial_scope'], record['initial_proof'], f'initial:{seed}')
        check_scope(record, SCOPE_ARMS[1])
        check_repair(record, seed, identity)
        if record['repair'] is not None:
            check_context(record['repair'], arm, spec)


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
                raise ValueError(f'an unexpected conditional repair outcome appeared on {identity}')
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
