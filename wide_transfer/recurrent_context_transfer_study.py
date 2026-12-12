"""Register and verify the held-out transfer of balanced context learning."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from importlib import import_module
from itertools import product
from pathlib import Path
from random import Random
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_csv, write_json
from online_study.__main__ import compressed_records
from wide_transfer import recurrent_screen_study as shared
from wide_transfer.envelope_panel import OUTSIDE
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.protected_prefix_study import roster
from wide_transfer.recurrent_context_transfer_evaluation import ARMS, EARLY_CLOCK, early_clock, scope_at, verdict
from wide_transfer.recurrent_replication_evaluation import NOMINATED_LAWS
from wide_transfer.scope_monitor_evaluation import LAWS
from wide_transfer.triggered_audit_transfer import PHASES


DRAWS = tuple(range(1198000, 1201072))
ENGINEERING = 1201499
QUALIFICATION_SHARDS, REFUSAL_SHARDS = 64, 8


def matrix(design):
    design.lock()
    families = design.PANEL.families
    qualifying = {family for family, spec in families.items() if spec.qualified}
    partitions = {family: QUALIFICATION_SHARDS if spec.qualified else REFUSAL_SHARDS for family, spec in families.items()}
    if (tuple(design.DRAWS) != DRAWS or design.ENGINEERING != ENGINEERING or design.SHARDS != partitions
            or len(families) != 4 or len(qualifying) != 3 or design.PANEL.controls != 2
            or set(design.NOMINATIONS) != qualifying or set(design.NOMINATIONS.values()) != set(NOMINATED_LAWS)
            or design.PANEL.nominations != design.NOMINATIONS or design.NOMINATIONS.get(design.MEMORY_FAMILY) != 'objective'
            or any(tuple(design.regimes(family)) != (LAWS if spec.qualified else OUTSIDE)
                   for family, spec in families.items())):
        raise ValueError('the panel must preserve the frozen arms, laws, draw partitions, and nominated edits')
    jobs = [dict(family=family, shard=shard) for family, count in partitions.items() for shard in range(count)]
    return dict(include=sorted(jobs, key=lambda job: (job['shard'], job['family'])))


def validate(panel, row, identity):
    with patch.object(shared, 'ARMS', ARMS):
        shared.validate(panel, row, identity)
    family, law, draw = identity
    if not panel.families[family].qualified:
        return
    baseline = row['baseline']
    seed = f'{panel.namespace}:{family}:{draw}'
    clock = early_clock(seed, row['switch'])
    if row['early_clock'] != clock:
        raise ValueError('the early checkpoint requires the independent registered draw')
    for ledger in row['arms'].values():
        for phase, moment in zip((*PHASES, EARLY_CLOCK), (*row['clocks'], clock), strict=True):
            score = ledger['scores'][phase]
            if any(score[key] != value for key, value in scope_at(ledger, moment).items()):
                raise ValueError('memory scope must agree with the chronological proposal and deployment records')
        score = ledger['scores'][EARLY_CLOCK]
        ticket = live_at(ledger['timeline'], clock)
        operation = live_at(ledger['receipt']['release_probability'], clock)
        assessment = score['guarded']
        offered = ticket is not None and Random(f'fresh-guarded-role:{seed}:{EARLY_CLOCK}').random() < operation
        if (score['active'] != (ticket is not None) or score['operation'] != operation
                or not 0. <= assessment['minimum'] <= assessment['value'] <= row['ceiling']
                or assessment['harm'] and assessment['minimum'] >= baseline['value']
                or ticket is None and assessment != baseline
                or score['offered_value'] != baseline['value']+operation*(assessment['value']-baseline['value'])
                or score['offered_harm'] != (offered and assessment['harm'])
                or score['offered_disagreement'] != (offered and assessment['exposed'])
                or score['early_losses'] != any(loss <= clock for loss in ledger['live_losses'])):
            raise ValueError('the early checkpoint must measure the protected policy actually available then')


def evaluate(identity, registration):
    panel = import_module(registration).PANEL
    row = panel.case(*identity)
    validate(panel, row, identity)
    return row


def generate(design, family, shard, output, engineering, workers):
    seal = design.lock()
    identities = tuple(roster(design, family, shard, engineering=engineering))
    output.mkdir(parents=True, exist_ok=True)
    path = output / f'{family}-{shard}.jsonl.gz'
    compute = partial(evaluate, registration=design.__name__)
    with compressed_records(path) as emit:
        if workers == 1:
            for identity in identities:
                emit(compute(identity))
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                for row in pool.map(compute, identities, chunksize=2):
                    emit(row)
    write_json(path.with_suffix('.json'), dict(sha256=file_hash(path), lock=seal, rows=len(identities)))


def assemble(design, source, output):
    matrix(design)
    seal = design.lock()
    paths = sorted(source.rglob('*.json'))
    fragments = {path.stem: read_json(path) for path in paths}
    if len(paths) != len(fragments) or set(fragments) != set(design.SHARDS):
        raise ValueError('the report needs one verified fragment per registered family')
    cells, receipts = [], []
    for family, count in design.SHARDS.items():
        fragment = fragments[family]
        qualified = design.PANEL.families[family].qualified
        expected_cells = set(product(design.regimes(family), ARMS, (*PHASES, EARLY_CLOCK))) if qualified else set(
            product(design.regimes(family), (None,), (None,)))
        observed_cells = {(cell['regime'], cell.get('arm'), cell.get('phase')) for cell in fragment['cells']}
        observed_shards = {(row['family'], row['shard']) for row in fragment['receipts']}
        if (observed_shards != {(family, shard) for shard in range(count)} or len(fragment['receipts']) != count
                or observed_cells != expected_cells or len(fragment['cells']) != len(expected_cells)
                or any(cell['family'] != family or cell['draws'] != len(DRAWS) or cell['qualified'] != qualified
                       for cell in fragment['cells'])
                or any(row['lock'] != seal or row['rows'] != len(design.regimes(family))*len(DRAWS[row['shard']::count])
                       for row in fragment['receipts'])):
            raise ValueError('a verified family fragment must preserve its complete three-clock roster')
        cells.extend(fragment['cells'])
        receipts.extend(fragment['receipts'])
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'cells.csv', cells)
    write_csv(output / 'source-receipts.csv', receipts)
    write_json(output / 'verdict.json', verdict(cells, design.MEMORY_FAMILY))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registration', required=True)
    commands = parser.add_subparsers(dest='operation', required=True)
    commands.add_parser('matrix')
    runner = commands.add_parser('generate')
    runner.add_argument('--family', required=True)
    runner.add_argument('--shard', type=int, required=True)
    runner.add_argument('--output', type=Path, required=True)
    runner.add_argument('--engineering', action='store_true')
    runner.add_argument('--workers', type=int, default=1)
    report = commands.add_parser('family-report')
    report.add_argument('--family', required=True)
    report.add_argument('--source', type=Path, required=True)
    report.add_argument('--output', type=Path, required=True)
    final = commands.add_parser('assemble')
    final.add_argument('--source', type=Path, required=True)
    final.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    design = import_module(args.registration)
    if args.operation == 'matrix':
        print(json.dumps(matrix(design)))
    elif args.operation == 'generate':
        generate(design, args.family, args.shard, args.output, args.engineering, args.workers)
    elif args.operation == 'family-report':
        shared.family_report(design, args.family, args.source, args.output)
    else:
        assemble(design, args.source, args.output)
