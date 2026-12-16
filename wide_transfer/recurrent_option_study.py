"""Run and independently assemble the recurrent option transfer qualification."""

import argparse
from importlib import import_module
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_csv, write_json
from online_study.__main__ import compressed_records
from wide_transfer import repeat_assurance_study as previous
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.recurrent_option_evaluation import ARMS, standardize, verdict
from wide_transfer.recurrent_option_receipts import verify
from wide_transfer.triggered_audit_transfer import PHASES


DRAWS = tuple(range(1180000, 1181536))
ENGINEERING = 1181599
QUALIFICATION_SHARDS, REFUSAL_SHARDS = previous.QUALIFICATION_SHARDS, previous.REFUSAL_SHARDS


def matrix(design):
    design.lock()
    families = design.PANEL.families
    partitions = {name: QUALIFICATION_SHARDS if spec.qualified else REFUSAL_SHARDS for name, spec in families.items()}
    if (sum(spec.qualified for spec in families.values()) != 3 or design.PANEL.controls != 2
            or tuple(design.DRAWS) != DRAWS or design.ENGINEERING != ENGINEERING or design.SHARDS != partitions
            or any(tuple(design.regimes(name)) != previous.LAWS for name, spec in families.items() if spec.qualified)):
        raise ValueError('the seal requires three new families, all laws and clocks, and both refusal cases')
    jobs = [dict(family=family, shard=shard) for family, count in partitions.items() for shard in range(count)]
    return dict(include=sorted(jobs, key=lambda job: (job['shard'], job['family'])))


def validate(panel, row, identity):
    family, law, draw = identity
    seed = f'{panel.namespace}:{family}:{draw}'
    switch, clocks = previous.schedule(seed)
    arms = row['arms']
    if (identity != (row['family'], row['regime'], row['draw']) or row['switch'] != switch
            or tuple(row['clocks']) != clocks or set(arms) != set(ARMS)):
        raise ValueError('the candidate learners must face the same original draws and clocks')
    spec = panel.families[family]
    if not spec.qualified:
        if any(arm != dict(refused=True, spent=0) for arm in arms.values()):
            raise ValueError('a refusal condition must issue zero commands or releases')
        return
    baseline, witness, ceiling = row['baseline'], row['witness'], row['ceiling']
    if (ceiling != panel.ceiling(family, law) or baseline['minimum'] != baseline['value'] or baseline['value'] != spec.baseline
            or not spec.baseline <= witness['minimum'] <= witness['value'] <= ceiling <= 1.):
        raise ValueError('the test requires an independently fixed reference and a complete feasible witness')
    comparator, primary = (arms[arm] for arm in ARMS)
    previous.validate_record(dict(comparator, repair=None, scope_exits=()), baseline, ceiling, spec.horizon, switch, clocks, identity)
    reviewed = comparator['review']
    accounted = comparator
    if reviewed is not None and comparator['repair']['proof'] is None:
        accounted = dict(comparator, repair=dict(comparator['repair'], candidate=None))
    previous.check_budget(accounted, previous.ADMISSION_ARMS[-1], spec.horizon+1)
    previous.check_audit(comparator['initial_scope'], comparator['initial_proof'], f'initial:{seed}')
    ticket, finished = previous.released_ticket(panel, identity, seed, ARMS[0], comparator, spec)
    if finished is not None and previous.tuples(previous.live_at(comparator['timeline'], finished)) != ticket:
        raise ValueError('the comparator must follow its unchanged independent review')
    previous.replay_monitor(comparator)
    native = panel.construct(family, law, switch, f'verify:{seed}')
    try:
        verify(primary['receipt'], native.pressure_capability(), spec.baseline, spec.horizon+1, seed)
    finally:
        native.close()
    expected = standardize(primary['receipt'])
    if any(previous.tuples(primary[k]) != previous.tuples(value) for k, value in expected.items()):
        raise ValueError('aggregate scoring must use the recorded certified policies and raw losses')
    for phase, clock in zip(PHASES, clocks, strict=True):
        value = primary['scores'][phase]
        candidate = value['guarded']
        active = previous.live_at(primary['timeline'], clock) is not None
        if (value['active'] != active or value['offered_value'] != baseline['value']
                + OPERATIONAL * (candidate['value'] - baseline['value'])
                or not 0 <= candidate['minimum'] <= candidate['value'] <= ceiling
                or not active and candidate != baseline):
            raise ValueError('fresh recurrent outcomes must follow the metered operational policy')


def generate(design, family, shard, output, engineering):
    lock = design.lock()
    output.mkdir(parents=True, exist_ok=True)
    path = output / f'{family}-{shard}.jsonl.gz'
    count = 0
    with compressed_records(path) as emit:
        for identity in previous.roster(design, family, shard, engineering):
            record = design.PANEL.case(*identity)
            validate(design.PANEL, record, identity)
            emit(record)
            count += 1
    write_json(path.with_suffix('.json'), dict(sha256=file_hash(path), lock=lock, rows=count))


def family_report(design, family, source, output, replay=None):
    seal = design.lock()
    roster = {f'{family}-{index}.jsonl.gz': index for index in range(design.SHARDS[family])}
    paths = sorted(source.rglob('*.jsonl.gz'))
    if len(paths) != len(roster) or {path.name for path in paths} != set(roster):
        raise ValueError('replay requires every signed source shard exactly once')
    groups = {law: [] for law in design.regimes(family)}
    receipts = []
    for path in paths:
        index = roster[path.name]
        expected = set(previous.roster(design, family, index))
        proof, rows = previous.verified_shard(path, seal)
        receipts.append(dict(family=family, shard=index, **proof))
        for row in rows:
            identity = row['family'], row['regime'], row['draw']
            expected.remove(identity)
            if replay:
                validate(design.PANEL, row, identity)
            for ledger in row['arms'].values():
                if ledger.get('repair') is not None:
                    ledger['repair'] = {key: ledger['repair'][key] for key in ('start', 'finish', 'approved')}
                ledger.pop('review', None)
                if 'receipt' in ledger:
                    ledger['receipt'] = dict(attempts=[
                        dict(item, audit={k: val for k, val in item['audit'].items() if k not in ('pressure', 'ordinary')})
                        for item in ledger['receipt']['attempts']])
            groups[identity[1]].append(row)
        if expected:
            raise ValueError('a source shard omitted original qualifying cases')
    cells = [cell for law, rows in groups.items()
             for cell in design.PANEL.aggregate(family, law, sorted(rows, key=lambda item: item['draw']))]
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / f'{family}.json', dict(cells=cells, receipts=receipts))


def assemble(design, source, output):
    matrix(design)
    paths = sorted(source.rglob('*.json'))
    fragments = {path.stem: read_json(path) for path in paths}
    if len(paths) != len(fragments) or set(fragments) != set(design.SHARDS):
        raise ValueError('the final report requires exactly one verified fragment per family')
    receipts, cells = [], []
    for family, count in design.SHARDS.items():
        fragment = fragments[family]
        expected = {(family, shard) for shard in range(count)}
        if (len(fragment['receipts']) != count or {(row['family'], row['shard']) for row in fragment['receipts']} != expected
                or any(cell['family'] != family for cell in fragment['cells'])):
            raise ValueError('a family fragment changed the sealed source roster')
        receipts.extend(fragment['receipts'])
        cells.extend(fragment['cells'])
    if sum(item['rows'] for item in receipts) != len(DRAWS) * sum(len(design.regimes(family)) for family in design.SHARDS):
        raise ValueError('the final score needs the full outcome roster')
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'cells.csv', cells)
    write_csv(output / 'source-receipts.csv', receipts)
    write_json(output / 'verdict.json', verdict(cells))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registration', required=True)
    commands = parser.add_subparsers(dest='operation', required=True)
    commands.add_parser('matrix')
    generator = commands.add_parser('generate')
    generator.add_argument('--family', required=True)
    generator.add_argument('--shard', type=int, required=True)
    generator.add_argument('--output', type=Path, required=True)
    generator.add_argument('--engineering', action='store_true')
    reporter = commands.add_parser('family-report')
    reporter.add_argument('--family', required=True)
    reporter.add_argument('--source', type=Path, required=True)
    reporter.add_argument('--output', type=Path, required=True)
    reporter.add_argument('--replay', action='store_true')
    assembly = commands.add_parser('assemble')
    assembly.add_argument('--source', type=Path, required=True)
    assembly.add_argument('--output', type=Path, required=True)
    settings = parser.parse_args()
    design = import_module(settings.registration)
    if settings.operation == 'matrix':
        print(json.dumps(matrix(design)))
    elif settings.operation == 'generate':
        generate(design, settings.family, settings.shard, settings.output, settings.engineering)
    elif settings.operation == 'family-report':
        family_report(design, settings.family, settings.source, settings.output, replay=settings.replay)
    else:
        assemble(design, settings.source, settings.output)
