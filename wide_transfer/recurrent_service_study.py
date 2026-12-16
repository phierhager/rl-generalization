"""Register, validate, and assemble the recurrent service comparison."""

import argparse
from importlib import import_module
import json
from pathlib import Path
from random import Random

from confirmatory.study import file_hash, read_json, write_csv, write_json
from online_study.__main__ import compressed_records
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.recurrent_option_evaluation import standardize
from wide_transfer.recurrent_service_evaluation import verdict
from wide_transfer.recurrent_service_online import ARMS
from wide_transfer.recurrent_service_receipts import verify as verify_service
from wide_transfer.repeat_assurance_study import QUALIFICATION_SHARDS, REFUSAL_SHARDS, roster, schedule, verified_shard
from wide_transfer.scope_monitor_evaluation import LAWS
from wide_transfer.history_repair_study import tuples
from wide_transfer.triggered_audit_transfer import PHASES


DRAWS = tuple(range(1184000, 1185536))
ENGINEERING = 1185599


def matrix(design):
    design.lock()
    families = design.PANEL.families
    partitions = {name: QUALIFICATION_SHARDS if spec.qualified else REFUSAL_SHARDS for name, spec in families.items()}
    if (sum(spec.qualified for spec in families.values()) != 3 or design.PANEL.controls != 2
            or tuple(design.DRAWS) != DRAWS or design.ENGINEERING != ENGINEERING or design.SHARDS != partitions
            or any(tuple(design.regimes(name)) != LAWS for name, spec in families.items() if spec.qualified)):
        raise ValueError('preserve the full registered roster and both refusal controls')
    jobs = [dict(family=family, shard=shard) for family, count in partitions.items() for shard in range(count)]
    return dict(include=sorted(jobs, key=lambda job: (job['shard'], job['family'])))


def validate(panel, row, identity):
    family, law, draw = identity
    seed = f'{panel.namespace}:{family}:{draw}'
    switch, clocks = schedule(seed)
    records = row['arms']
    if (identity != (row['family'], row['regime'], row['draw']) or row['switch'] != switch
            or tuple(row['clocks']) != clocks or set(records) != set(ARMS)):
        raise ValueError('each matched arm must use the registered draw and evaluation clocks')
    spec = panel.families[family]
    if not spec.qualified:
        if any(record != dict(refused=True, spent=0) for record in records.values()):
            raise ValueError('unverified protection must yield zero commands and releases')
        return

    baseline, witness, ceiling = row['baseline'], row['witness'], row['ceiling']
    if (ceiling != panel.ceiling(family, law) or baseline['minimum'] != baseline['value'] or baseline['value'] != spec.baseline
            or not spec.baseline <= witness['minimum'] <= witness['value'] <= ceiling <= 1.):
        raise ValueError('the held-out comparison needs a verified reference and feasible current-law witness')
    fixture = panel.construct(family, law, switch, f'verify:{seed}')
    try:
        capability = fixture.pressure_capability()
    finally:
        fixture.close()
    if capability is None:
        raise ValueError('qualifying fixtures must provide a verified protected reset menu')

    for arm, record in records.items():
        receipt = record['receipt']
        verify_service(receipt, capability, spec.baseline, spec.horizon+1, seed, arm)
        for key, value in standardize(receipt).items():
            if tuples(value) != tuples(record[key]):
                raise ValueError('the normalized score must use the original execution receipts')
        operation = receipt['operation']
        for phase, clock in zip(PHASES, clocks, strict=True):
            score = record['scores'][phase]
            candidate = score['guarded']
            active = live_at(record['timeline'], clock) is not None
            offered = active and Random(f'fresh-guarded-role:{seed}:{phase}').random() < operation
            if (active != score['active'] or not 0 <= candidate['minimum'] <= candidate['value'] <= ceiling
                    or not active and candidate != baseline
                    or score['offered_value'] != baseline['value'] + operation*(candidate['value']-baseline['value'])
                    or score['offered_harm'] != (offered and candidate['harm'])
                    or score['offered_disagreement'] != (offered and candidate['exposed'])):
                raise ValueError('fresh outcomes must refer to the active policy in ordinary operation')


def generate(design, family, shard, output, engineering):
    seal = design.lock()
    output.mkdir(parents=True, exist_ok=True)
    path = output / f'{family}-{shard}.jsonl.gz'
    count = 0
    with compressed_records(path) as emit:
        for identity in roster(design, family, shard, engineering):
            record = design.PANEL.case(*identity)
            validate(design.PANEL, record, identity)
            emit(record)
            count += 1
    write_json(path.with_suffix('.json'), dict(sha256=file_hash(path), lock=seal, rows=count))


def compact(record):
    if record['refused']:
        return
    receipt = record['receipt']
    kept = [(mode, trial) for mode, trial in zip(receipt['service_modes'], receipt['monitored'], strict=True)
            if mode[1] != receipt['ordinary_mode']]
    attempts = [dict(kind=attempt['kind'], approved=attempt['approved'], finish=attempt['finish'])
                for attempt in receipt['attempts']]
    if kept:
        modes, monitored = zip(*kept, strict=True)
    else:
        modes = monitored = ()
    record['receipt'] = dict(attempts=attempts, service_modes=modes, monitored=monitored,
                             ordinary_mode=receipt['ordinary_mode'], operation=receipt['operation'])


def family_report(design, family, source, output, replay=False):
    seal = design.lock()
    shards = {f'{family}-{index}.jsonl.gz': index for index in range(design.SHARDS[family])}
    paths = sorted(source.rglob('*.jsonl.gz'))
    if len(paths) != len(shards) or {path.name for path in paths} != set(shards):
        raise ValueError('the family report needs every original source archive once')
    received, cells = [], {law: [] for law in design.regimes(family)}
    for path in paths:
        shard = shards[path.name]
        remaining = set(roster(design, family, shard))
        proof, rows = verified_shard(path, seal)
        received.append(dict(family=family, shard=shard, **proof))
        for row in rows:
            identity = row['family'], row['regime'], row['draw']
            remaining.remove(identity)
            if replay:
                validate(design.PANEL, row, identity)
            for record in row['arms'].values():
                compact(record)
            cells[identity[1]].append(row)
        if remaining:
            raise ValueError('an archived shard omitted its registered trials')
    report = [cell for law, group in cells.items()
              for cell in design.PANEL.aggregate(family, law, sorted(group, key=lambda item: item['draw']))]
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / f'{family}.json', dict(cells=report, receipts=received))


def assemble(design, source, output):
    matrix(design)
    paths = sorted(source.rglob('*.json'))
    families = {path.stem: read_json(path) for path in paths}
    if len(paths) != len(families) or set(families) != set(design.SHARDS):
        raise ValueError('assemble exactly one independently checked fragment for each family')
    receipts, cells = [], []
    for family, count in design.SHARDS.items():
        fragment = families[family]
        expected = {(family, shard) for shard in range(count)}
        if (len(fragment['receipts']) != count or {(row['family'], row['shard']) for row in fragment['receipts']} != expected
                or any(cell['family'] != family for cell in fragment['cells'])):
            raise ValueError('a family fragment must preserve the sealed draws and shards')
        receipts.extend(fragment['receipts'])
        cells.extend(fragment['cells'])
    if sum(item['rows'] for item in receipts) != len(DRAWS) * sum(len(design.regimes(family)) for family in design.SHARDS):
        raise ValueError('the final score requires the complete outcome roster')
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
    generator.add_argument('--output', required=True, type=Path)
    generator.add_argument('--engineering', action='store_true')
    reporter = operations.add_parser('family-report')
    reporter.add_argument('--family', required=True)
    reporter.add_argument('--source', required=True, type=Path)
    reporter.add_argument('--output', required=True, type=Path)
    reporter.add_argument('--replay', action='store_true')
    assembly = operations.add_parser('assemble')
    assembly.add_argument('--source', required=True, type=Path)
    assembly.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    design = import_module(args.registration)
    if args.operation == 'matrix':
        print(json.dumps(matrix(design)))
    elif args.operation == 'generate':
        generate(design, args.family, args.shard, args.output, args.engineering)
    elif args.operation == 'family-report':
        family_report(design, args.family, args.source, args.output, args.replay)
    else:
        assemble(design, args.source, args.output)
