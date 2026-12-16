"""Run the preregistered held-out feedback comparison on all sealed source shards."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from importlib import import_module
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import file_hash, write_json
from online_study.__main__ import compressed_records
from wide_transfer import recurrent_context_transfer_study as prior
from wide_transfer import recurrent_screen_study as shared
from wide_transfer.protected_prefix_study import roster
from wide_transfer.recurrent_feedback_transfer_evaluation import ARMS, validate, verdict


DRAWS = tuple(range(1203000, 1206072))
ENGINEERING = 1206499
QUALIFICATION_SHARDS = prior.QUALIFICATION_SHARDS
REFUSAL_SHARDS = prior.REFUSAL_SHARDS


def matrix(design):
    with patch.object(prior, 'DRAWS', DRAWS), patch.object(prior, 'ENGINEERING', ENGINEERING):
        return prior.matrix(design)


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
    def final(cells, _memory_family):
        return verdict(cells)

    with (patch.object(prior, 'DRAWS', DRAWS), patch.object(prior, 'ENGINEERING', ENGINEERING),
          patch.object(prior, 'ARMS', ARMS), patch.object(prior, 'verdict', final)):
        prior.assemble(design, source, output)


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
