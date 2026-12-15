"""Recover omitted jobs without replacing the registered source histories."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import read_json
from wide_transfer import return_probe_budget_study as design
from wide_transfer.verify import ROOT


REQUEST = ROOT / 'wide_transfer/return-probe-budget-development-recovery-request.json'
ORIGINAL_RUN = 49520769009
ORIGINAL_COMMIT = '2174f8c2219c9c2ceaba95e36c6106532cf4c7b6'


def source_name(job):
    return f"{design.BASE}-source-{job['task']}-{job['law']}-{job['shard']}"


def recovery_plan():
    request = read_json(REQUEST)
    lock = design.lock()
    if (request['run'] != ORIGINAL_RUN or request['commit'] != ORIGINAL_COMMIT or request['registration'] != lock):
        raise ValueError('recover only the original frozen experiment')
    expected = {source_name(job): job for job in design.matrix()}
    existing = {item['name'] for item in request['preserved_sources']}
    if len(existing) != len(request['preserved_sources']) or not existing <= set(expected):
        raise ValueError('the preserved roster must include only registered source shards exactly once')
    missing = [job for name, job in expected.items() if name not in existing]
    if request['missing'] != missing:
        raise ValueError('the recovery request must list precisely the missing registered shards')
    return lock, existing, missing


def engineer(output):
    lock, _, missing = recovery_plan()
    with design.registration(design), patch.object(design.harness, 'seal', lambda: lock):
        for job in design.matrix(1):
            design.harness.generate(job['task'], job['law'], 0, output, True, 1)
    return missing


def report(original, recovered, output):
    lock, expected_original, missing = recovery_plan()
    expected_recovered = {source_name(job) for job in missing}
    retained = {path.parent.name for path in original.glob('*/*.jsonl.gz')}
    replaced = {path.parent.name for path in recovered.glob('*/*.jsonl.gz')}
    if retained != expected_original or replaced != expected_recovered or retained & replaced:
        raise ValueError('report needs the preserved and recovered rosters to match the request')
    with design.registration(design), patch.object(design.harness, 'seal', lambda: lock):
        design.harness.assemble(original.parent, output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest='operation', required=True)
    engine = subparsers.add_parser('engineer')
    engine.add_argument('--output', type=Path, required=True)
    assemble = subparsers.add_parser('report')
    for name in ('original', 'recovered', 'output'):
        assemble.add_argument(f'--{name}', type=Path, required=True)
    args = vars(parser.parse_args())
    if args.pop('operation') == 'engineer':
        print('matrix=' + json.dumps({'include': engineer(**args)}))
    else:
        report(**args)
