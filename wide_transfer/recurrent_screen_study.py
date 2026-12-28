"""Generate, independently validate, and assemble fixed recurrent-screen comparisons."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from importlib import import_module
import json
from pathlib import Path
from random import Random

from confirmatory.study import file_hash, read_json, write_csv, write_json
from online_study.__main__ import compressed_records
from wide_transfer.envelope_panel import OUTSIDE
from wide_transfer.history_repair_study import tuples
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.protected_prefix_study import roster
from wide_transfer.recurrent_failure_budget_receipts import verify
from wide_transfer.recurrent_option_evaluation import standardize
from wide_transfer.recurrent_screen_evaluation import ARMS, INTERVALS, stages, verdict
from wide_transfer.reset_role_evaluation import schedule
from wide_transfer.scope_monitor_evaluation import LAWS
from wide_transfer.triggered_audit_transfer import PHASES


DRAWS = tuple(range(1188000, 1191072))
ENGINEERING = 1191499
QUALIFICATION_SHARDS, REFUSAL_SHARDS = 64, 8


def matrix(design):
    design.lock()
    families = design.PANEL.families
    partitions = {family: QUALIFICATION_SHARDS if spec.qualified else REFUSAL_SHARDS for family, spec in families.items()}
    if (tuple(design.DRAWS) != DRAWS or design.ENGINEERING != ENGINEERING or design.SHARDS != partitions
            or len(families) != 4 or sum(spec.qualified for spec in families.values()) != 3 or design.PANEL.controls != 2
            or any(tuple(design.regimes(family)) != (LAWS if spec.qualified else OUTSIDE)
                   for family, spec in families.items())):
        raise ValueError('the qualification must preserve the frozen families, laws, and draw partitions')
    jobs = [dict(family=family, shard=shard) for family, count in partitions.items() for shard in range(count)]
    return dict(include=sorted(jobs, key=lambda job: (job['shard'], job['family'])))


def validate(panel, row, identity):
    family, law, draw = identity
    seed = f'{panel.namespace}:{family}:{draw}'
    switch, clocks = schedule(seed)
    arms = row['arms']
    if (identity != (row['family'], row['regime'], row['draw']) or row['switch'] != switch
            or tuple(row['clocks']) != clocks or set(arms) != set(ARMS)):
        raise ValueError('the comparison must preserve the draw, hidden switch, clocks, and declared arms')
    spec = panel.families[family]
    if not spec.qualified:
        if any(record != dict(refused=True, spent=0) for record in arms.values()):
            raise ValueError('absent or contradicted safety evidence must cause zero-spend refusal')
        return

    baseline, witness, ceiling = row['baseline'], row['witness'], row['ceiling']
    if (ceiling != panel.ceiling(family, law) or ceiling > 1. or baseline['minimum'] != baseline['value']
            or baseline['value'] != spec.baseline or not spec.baseline <= witness['minimum'] <= witness['value'] <= ceiling):
        raise ValueError('every family needs an independently assessed reference and a feasible witness')
    world = panel.construct(family, law, switch, f'verify:{seed}')
    try:
        capability = world.pressure_capability()
    finally:
        world.close()
    if capability is None:
        raise ValueError('the qualifying family must supply a verified pressure menu')
    for record in arms.values():
        receipt = record['receipt']
        verify(receipt, capability, spec.baseline, spec.horizon+1, seed, INTERVALS, True)
        if any(tuples(value) != tuples(record[key]) for key, value in standardize(receipt).items()):
            raise ValueError('the checkpoint record must preserve the independently audited service ledger')
        for phase, clock in zip(PHASES, clocks, strict=True):
            score = record['scores'][phase]
            policy = live_at(record['timeline'], clock)
            probability = live_at(receipt['release_probability'], clock)
            candidate = score['guarded']
            offered = policy is not None and Random(f'fresh-guarded-role:{seed}:{phase}').random() < probability
            if (score['active'] != (policy is not None) or score['operation'] != probability
                    or not 0. <= probability <= 1. or (policy is None) != (probability == 0.)
                    or not 0. <= candidate['minimum'] <= candidate['value'] <= ceiling
                    or candidate['harm'] and candidate['minimum'] >= spec.baseline
                    or not 0. <= candidate['displacement'] <= 1.
                    or score['stages'] != stages(record, clock, switch)
                    or policy is None and candidate != baseline
                    or score['offered_value'] != baseline['value'] + probability*(candidate['value']-baseline['value'])
                    or score['offered_harm'] != (offered and candidate['harm'])
                    or score['offered_disagreement'] != (offered and candidate['exposed'])):
                raise ValueError('fresh outcomes must belong to the currently available policy and its actual operating share')


def evaluate(identity, registration):
    panel = import_module(registration).PANEL
    row = panel.case(*identity)
    validate(panel, row, identity)
    return row


def generate(design, family, shard, output, engineering, workers):
    seal = design.lock()
    output.mkdir(parents=True, exist_ok=True)
    path = output / f'{family}-{shard}.jsonl.gz'
    ordered = tuple(roster(design, family, shard, engineering=engineering))
    compute = partial(evaluate, registration=design.__name__)
    with compressed_records(path) as emit:
        if workers == 1:
            for identity in ordered:
                emit(compute(identity))
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                for row in pool.map(compute, ordered, chunksize=2):
                    emit(row)
    write_json(path.with_suffix('.json'), dict(sha256=file_hash(path), lock=seal, rows=len(ordered)))


def compact(record):
    if not record['refused']:
        for key in set(record)-{'scores', 'live_losses', 'alarms', 'paid'}:
            del record[key]


def family_report(design, family, source, output):
    seal = design.lock()
    shards = {f'{family}-{index}.jsonl.gz': index for index in range(design.SHARDS[family])}
    paths = sorted(source.rglob('*.jsonl.gz'))
    if len(paths) != len(shards) or set(shards) != {path.name for path in paths}:
        raise ValueError('the family report must use every original signed source once')
    groups, receipts = {law: [] for law in design.regimes(family)}, []
    for path in paths:
        index = shards[path.name]
        expected = set(roster(design, family, index))
        proof, rows = verified_shard(path, seal)
        receipts.append(dict(family=family, shard=index, **proof))
        for row in rows:
            expected.remove((row['family'], row['regime'], row['draw']))
            for record in row['arms'].values():
                compact(record)
            groups[row['regime']].append(row)
        if expected:
            raise ValueError('a source archive omitted one or more registered draws')
    cells = [cell for law, group in groups.items()
             for cell in design.PANEL.aggregate(family, law, sorted(group, key=lambda row: row['draw']))]
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / f'{family}.json', dict(cells=cells, receipts=receipts))


def assemble(design, source, output):
    matrix(design)
    paths = sorted(source.rglob('*.json'))
    reports = {path.stem: read_json(path) for path in paths}
    if len(paths) != len(reports) or set(reports) != set(design.SHARDS):
        raise ValueError('assemble exactly one verified report per family')
    cells, receipts = [], []
    for family, count in design.SHARDS.items():
        report = reports[family]
        expected = {(family, shard) for shard in range(count)}
        expected_cells = {(law, arm, clock) for law in design.regimes(family) for arm in ARMS for clock in PHASES}
        if not design.PANEL.families[family].qualified:
            expected_cells = {(law, None, None) for law in design.regimes(family)}
        actual_cells = {(cell['regime'], cell.get('arm'), cell.get('phase')) for cell in report['cells']}
        if (len(report['receipts']) != count or {(row['family'], row['shard']) for row in report['receipts']} != expected
                or actual_cells != expected_cells or len(report['cells']) != len(expected_cells)
                or any(cell['family'] != family or cell['draws'] != len(DRAWS)
                       or cell['qualified'] != design.PANEL.families[family].qualified for cell in report['cells'])):
            raise ValueError('the family report changed its registered shard roster')
        cells.extend(report['cells'])
        receipts.extend(report['receipts'])
    if sum(row['rows'] for row in receipts) != len(DRAWS) * sum(len(design.regimes(family)) for family in design.SHARDS):
        raise ValueError('the final result requires the complete sealed draw roster')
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
    generator.add_argument('--shard', type=int, required=True)
    generator.add_argument('--output', type=Path, required=True)
    generator.add_argument('--engineering', action='store_true')
    generator.add_argument('--workers', type=int, default=1)
    reporter = operations.add_parser('family-report')
    reporter.add_argument('--family', required=True)
    reporter.add_argument('--source', type=Path, required=True)
    reporter.add_argument('--output', type=Path, required=True)
    assembler = operations.add_parser('assemble')
    assembler.add_argument('--source', type=Path, required=True)
    assembler.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    design = import_module(args.registration)
    if args.operation == 'matrix':
        print(json.dumps(matrix(design)))
    elif args.operation == 'generate':
        generate(design, args.family, args.shard, args.output, args.engineering, args.workers)
    elif args.operation == 'family-report':
        family_report(design, args.family, args.source, args.output)
    else:
        assemble(design, args.source, args.output)
