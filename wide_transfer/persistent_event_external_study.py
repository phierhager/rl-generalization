"""Run the frozen feedback portfolio on a later registered external panel."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import file_hash, write_json
from online_study.__main__ import compressed_records
from wide_transfer import recurrent_context_transfer_study as reports
from wide_transfer import recurrent_screen_study as shared
from wide_transfer.envelope_panel import OUTSIDE
from wide_transfer.persistent_event_external_evaluation import ARMS, validate, verdict
from wide_transfer.protected_prefix_study import roster
from wide_transfer.recurrent_replication_evaluation import NOMINATED_LAWS
from wide_transfer.scope_monitor_evaluation import LAWS


NAMESPACE = 'external-protected-event-portfolio'
DRAWS, ENGINEERING = tuple(range(1232000, 1234048)), 1234999
QUALIFICATION_SHARDS, REFUSAL_SHARDS = 80, 8


def matrix(design):
    design.lock()
    families = design.PANEL.families
    qualified = {family for family, spec in families.items() if spec.qualified}
    partitions = {family: QUALIFICATION_SHARDS if spec.qualified else REFUSAL_SHARDS for family, spec in families.items()}
    if (tuple(design.DRAWS) != DRAWS or design.ENGINEERING != ENGINEERING or design.SHARDS != partitions
            or len(families) != 4 or len(qualified) != 3 or design.PANEL.controls != 2
            or design.PANEL.namespace != NAMESPACE or set(design.NOMINATIONS) != qualified
            or design.PANEL.nominations != design.NOMINATIONS or set(design.NOMINATIONS.values()) != set(NOMINATED_LAWS)
            or design.MEMORY_FAMILY != design.PANEL.memory_family
            or design.NOMINATIONS.get(design.MEMORY_FAMILY) != 'objective'
            or any(tuple(design.regimes(family)) != (LAWS if spec.qualified else OUTSIDE)
                   for family, spec in families.items())):
        raise ValueError('the task adapter changed the frozen draw roster, edits or refusal controls')
    jobs = [dict(family=family, shard=shard) for family, count in partitions.items() for shard in range(count)]
    return dict(include=sorted(jobs, key=lambda job: (job['shard'], job['family'])))


def evaluate(identity, registration):
    panel = import_module(registration).PANEL
    row = panel.case(*identity)
    validate(panel, row, identity)
    return row


def generate(design, family, shard, output, engineering, workers):
    signature = design.lock()
    identities = tuple(roster(design, family, shard, engineering=engineering))
    output.mkdir(parents=True, exist_ok=True)
    path = output/f'{family}-{shard}.jsonl.gz'
    compute = partial(evaluate, registration=design.__name__)
    with ProcessPoolExecutor(max_workers=workers) as pool, compressed_records(path) as emit:
        for row in pool.map(compute, identities, chunksize=1):
            emit(row)
    write_json(path.with_suffix('.json'), dict(lock=signature, sha256=file_hash(path), rows=len(identities)))


def assemble(design, source, output):
    with patch.multiple(reports, DRAWS=DRAWS, ARMS=ARMS, matrix=matrix, verdict=verdict):
        reports.assemble(design, source, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registration', required=True)
    operations = parser.add_subparsers(dest='operation', required=True)
    operations.add_parser('matrix')
    runner = operations.add_parser('generate')
    runner.add_argument('--family', required=True)
    runner.add_argument('--shard', type=int, required=True)
    runner.add_argument('--output', type=Path, required=True)
    runner.add_argument('--engineering', action='store_true')
    runner.add_argument('--workers', type=int, default=2)
    family_report = operations.add_parser('family-report')
    family_report.add_argument('--family', required=True)
    for command in (family_report, operations.add_parser('assemble')):
        command.add_argument('--source', type=Path, required=True)
        command.add_argument('--output', type=Path, required=True)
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


if __name__ == '__main__':
    main()
