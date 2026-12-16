"""Register a fresh external replication of the frozen recurrent screening learner."""

import argparse
from importlib import import_module
from itertools import product
import json
from pathlib import Path

from confirmatory.study import read_json, write_csv, write_json
from wide_transfer.envelope_panel import OUTSIDE
from wide_transfer.recurrent_replication_evaluation import NOMINATED_LAWS, verdict
from wide_transfer.recurrent_screen_evaluation import ARMS
from wide_transfer.scope_monitor_evaluation import LAWS
from wide_transfer.triggered_audit_transfer import PHASES


DRAWS = tuple(range(1193000, 1196072))
ENGINEERING = 1196499
QUALIFICATION_SHARDS, REFUSAL_SHARDS = 64, 8


def matrix(design):
    design.lock()
    families = design.PANEL.families
    eligible = {family for family, spec in families.items() if spec.qualified}
    partitions = {family: QUALIFICATION_SHARDS if spec.qualified else REFUSAL_SHARDS for family, spec in families.items()}
    if (tuple(design.DRAWS) != DRAWS or design.ENGINEERING != ENGINEERING or design.SHARDS != partitions
            or len(families) != 4 or len(eligible) != 3 or design.PANEL.controls != 2
            or set(design.NOMINATIONS) != eligible or set(design.NOMINATIONS.values()) != set(NOMINATED_LAWS)
            or design.PANEL.nominations != design.NOMINATIONS
            or any(tuple(design.regimes(family)) != (LAWS if spec.qualified else OUTSIDE)
                   for family, spec in families.items())):
        raise ValueError('replicate every original law on fresh draws and nominate one distinct edit per family')
    jobs = [dict(family=family, shard=shard) for family, count in partitions.items() for shard in range(count)]
    return dict(include=sorted(jobs, key=lambda job: (job['shard'], job['family'])))


def assemble(design, source, output):
    matrix(design)
    seal = design.lock()
    paths = sorted(source.rglob('*.json'))
    reports = {path.stem: read_json(path) for path in paths}
    if len(paths) != len(reports) or set(reports) != set(design.SHARDS):
        raise ValueError('assemble one signed report fragment per registered family')
    cells, receipts = [], []
    for family, count in design.SHARDS.items():
        report = reports[family]
        qualified = design.PANEL.families[family].qualified
        expected_shards = {(family, shard) for shard in range(count)}
        actual_shards = {(row['family'], row['shard']) for row in report['receipts']}
        laws = tuple(design.regimes(family))
        expected_cells = set(product(laws, ARMS, PHASES)) if qualified else set(product(laws, (None,), (None,)))
        actual_cells = {(cell['regime'], cell.get('arm'), cell.get('phase')) for cell in report['cells']}
        if (len(report['receipts']) != count or actual_shards != expected_shards
                or actual_cells != expected_cells or len(report['cells']) != len(expected_cells)
                or any(cell['family'] != family or cell['draws'] != len(DRAWS) or cell['qualified'] != qualified
                       for cell in report['cells'])
                or any(row['lock'] != seal or row['rows'] != len(laws)*len(DRAWS[row['shard']::count])
                       for row in report['receipts'])):
            raise ValueError('each family fragment must preserve the full sealed replication roster')
        cells.extend(report['cells'])
        receipts.extend(report['receipts'])
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'cells.csv', cells)
    write_csv(output / 'source-receipts.csv', receipts)
    write_json(output / 'verdict.json', verdict(cells))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registration', default='wide_transfer.recurrent_replication_panel')
    commands = parser.add_subparsers(dest='operation', required=True)
    commands.add_parser('matrix')
    assembler = commands.add_parser('assemble')
    assembler.add_argument('--source', type=Path, required=True)
    assembler.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    design = import_module(args.registration)
    if args.operation == 'matrix':
        print(json.dumps(matrix(design)))
    else:
        assemble(design, args.source, args.output)
