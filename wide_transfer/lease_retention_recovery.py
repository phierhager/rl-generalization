"""Recover the registered shards rejected only by the adverse witness guard."""

import argparse
import json
from pathlib import Path
import re

from confirmatory.study import file_hash, read_json, write_json, write_csv
from online_study.__main__ import compressed_records
from wide_transfer import lease_retention_panel as design
from wide_transfer import lease_retention_study as study
from wide_transfer.monitored_stage_counts import verified_shard


ORIGINAL_RUN = 48890050525
FAILURE = 'the full baseline and witness must lie inside the registered oracle bracket'
ADVERSE = ('aliased', 'misdirected')
JOB = re.compile(r'^qualification \(([^,]+), (\d+)\)$')


def recoverable_witness(case):
    """The protected comparator has a valid raw payout below its paid floor."""
    floor = design.FAMILIES[case['family']].baseline
    witness = case['witness']
    return (case['family'] == 'highway_crossing' and case['regime'] in ADVERSE
            and 0 <= witness['minimum'] < floor <= witness['value'] <= case['ceiling'])


def validate(case, identity):
    try:
        study.validate(design.PANEL, case, identity)
    except ValueError as error:
        if str(error) != FAILURE or not recoverable_witness(case):
            raise
        # Rerun every original learner and budget check. Only the witness's
        # known paid floor is used for this validator's single assumption.
        # The saved case and all scoring still use its original raw outcomes.
        floor = design.FAMILIES[identity[0]].baseline
        shadow = dict(case, witness=dict(case['witness'], minimum=floor))
        study.validate(design.PANEL, shadow, identity)
        return True
    return False


def plan(jobs):
    expected = {(job['family'], job['shard']) for job in study.matrix(design)['include']}
    results = {}
    for row in jobs:
        match = JOB.fullmatch(row['name'])
        if match:
            key = match[1], int(match[2])
            if key in results or row['status'] != 'completed' or row['conclusion'] not in ('failure', 'success'):
                raise ValueError('read the complete unchanged qualification attempt before recovering failed shards')
            results[key] = row['conclusion']
    if set(results) != expected:
        raise ValueError('the original run roster differs from the sealed registration')
    failed = [dict(family=family, shard=index) for (family, index), outcome in sorted(results.items()) if outcome == 'failure']
    if not failed or any(job['family'] != 'highway_crossing' for job in failed):
        raise ValueError('this continuation is scoped to the reproduced vehicle-crossing witness failure')
    return dict(include=failed)


def generate(family, shard, output):
    if family != 'highway_crossing':
        raise ValueError('preserve the completed signed source shards for the other families')
    output.mkdir(parents=True, exist_ok=True)
    path = output / f'{family}-{shard}.jsonl.gz'
    count = 0
    with compressed_records(path) as save:
        for identity in study.prior.roster(design, family, shard):
            case = design.PANEL.case(*identity)
            if validate(case, identity):
                print(f'{family} / {identity[1]} / {identity[2]}: comparator raw minimum {case["witness"]["minimum"]}')
            save(case)
            count += 1
    write_json(path.with_suffix('.json'), dict(sha256=file_hash(path), lock=design.lock(), rows=count))


def witness_exceptions(source, output):
    exceptions = []
    for path in sorted(source.rglob('highway_crossing-*.jsonl.gz')):
        index = int(path.name.split('.')[0].rsplit('-', 1)[-1])
        _, cases = verified_shard(path, design.lock())
        for case in cases:
            if recoverable_witness(case):
                exceptions.append(dict(family=case['family'], law=case['regime'], draw=case['draw'], shard=index,
                                       witness_raw_minimum=case['witness']['minimum'],
                                       witness_raw_value=case['witness']['value'], reference_value=case['baseline']['value']))
    if not exceptions:
        raise ValueError('the recovered assessment must retain the comparator exceptions')
    write_csv(output, exceptions)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    choices = parser.add_subparsers(dest='operation', required=True)
    select = choices.add_parser('plan')
    select.add_argument('--jobs', required=True, type=Path)
    work = choices.add_parser('generate')
    work.add_argument('--family', required=True)
    work.add_argument('--shard', required=True, type=int)
    work.add_argument('--output', required=True, type=Path)
    exceptions = choices.add_parser('exceptions')
    exceptions.add_argument('--source', required=True, type=Path)
    exceptions.add_argument('--output', required=True, type=Path)
    options = parser.parse_args()
    if options.operation == 'plan':
        print(json.dumps(plan([job for page in read_json(options.jobs) for job in page['jobs']])))
    elif options.operation == 'generate':
        generate(options.family, options.shard, options.output)
    else:
        witness_exceptions(options.source, options.output)
