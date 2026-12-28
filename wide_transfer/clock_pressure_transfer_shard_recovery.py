"""Recover absent clock-and-pressure shards by omitting an unused forecast array."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
from unittest.mock import patch

import numpy as np

from confirmatory.study import file_hash, read_json
from wide_transfer import clock_pressure_transfer_external as design
from wide_transfer import clock_return_lookahead_development as lookahead
from wide_transfer import verify_public_history_reuse_external_report as verification
from wide_transfer.verify import ROOT


REPO = 'phierhager/rl-generalization'
ORIGINAL_RUN = 49660457376
ORIGINAL_COMMIT = 'f93b10a2cac1b9d6e4258306acdf596770c3e8ba'
ORIGINAL_LOCK = 'e25df03851e518d500aaa3a75c013405a9c7ee0edd83b6baf1259badf1396cd0'
REQUEST = ROOT / 'wide_transfer/clock-pressure-transfer-recovery-request.json'
FILES = ('wide_transfer/clock_pressure_transfer_shard_recovery.py',
         '.github/workflows/wide-transfer-clock-pressure-transfer-shard-recovery.yml',
         'WIDE_TRANSFER_CLOCK_PRESSURE_RECOVERY.md')


def manifest():
    if design.lock() != ORIGINAL_LOCK:
        raise ValueError('recover only the exact original registered design')
    return dict(run=ORIGINAL_RUN, commit=ORIGINAL_COMMIT, registration=ORIGINAL_LOCK,
                files={name: file_hash(ROOT / name) for name in FILES})


def authenticate():
    if read_json(REQUEST) != manifest():
        raise ValueError('the shard recovery implementation or original roster changed')


def clock_credits(spec, _counts, time_weights):
    """Supply exactly the state indices and reward tensor consumed by the live caller."""
    words = {word: index for index, word in enumerate(spec.words)}
    terms = np.asarray([[spec.terms[word, action] for action in spec.commands] for word in spec.words],
                       dtype=int).reshape(len(words), len(spec.commands), 3)
    return words, None, time_weights[:, terms].sum(axis=-1)


@contextmanager
def repaired_evaluation():
    with patch.object(lookahead, 'forecast', clock_credits):
        yield


def api(endpoint, expression=None):
    args = ['gh', 'api', f'repos/{REPO}/actions/runs/{ORIGINAL_RUN}{endpoint}']
    if expression:
        args.extend(('--paginate', '--jq', expression))
    return subprocess.run(args, check=True, capture_output=True, text=True).stdout


def missing_jobs():
    metadata = json.loads(api(''))
    if metadata['head_sha'] != ORIGINAL_COMMIT or metadata['status'] != 'completed':
        raise ValueError('wait for the original registered run to finish')
    prefix = f'{design.BASE}-source-'
    expected = {f"{prefix}{job['task']}-{job['law']}-{job['shard']}": job for job in design.matrix()}
    names = [line for line in api('/artifacts?per_page=100',
                                  '.artifacts[]|select(.expired==false)|.name').splitlines() if line.startswith(prefix)]
    if len(set(names)) != len(names) or set(names) - set(expected):
        raise ValueError('the original run has an unexpected artifact roster')
    failures = set(api('/jobs?per_page=100', '.jobs[]|select(.conclusion!="success")|.name').splitlines())
    repairs = [expected[name] for name in sorted(set(expected) - set(names))]
    if not repairs:
        raise ValueError('the completed original run already has the entire registered roster')
    for job in repairs:
        name = f"comparison ({job['task']}, {job['law']}, {job['shard']})"
        if name not in failures:
            raise ValueError(f'missing source does not match a failed original job: {name}')
    return repairs


def recover(family, law, shard, output, workers=2):
    if not design.roster(family, law, shard):
        raise ValueError('the recovery job must use the original draw roster')
    with design.study.registration(design), repaired_evaluation():
        design.study.harness.generate(family, law, shard, output, False, workers)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    steps = cli.add_subparsers(dest='step', required=True)
    steps.add_parser('matrix')
    generated = steps.add_parser('recover')
    generated.add_argument('--family', required=True)
    generated.add_argument('--law', required=True)
    generated.add_argument('--shard', required=True, type=int)
    generated.add_argument('--output', required=True, type=Path)
    function = steps.add_parser('assemble')
    function.add_argument('--source', required=True, type=Path)
    function.add_argument('--output', required=True, type=Path)
    args = cli.parse_args()
    authenticate()
    if args.step == 'matrix':
        print(json.dumps({'include': missing_jobs()}, separators=(',', ':')))
    elif args.step == 'recover':
        recover(args.family, args.law, args.shard, args.output)
    else:
        with design.study.registration(design):
            design.study.harness.assemble(args.source, args.output)


if __name__ == '__main__':
    import sys

    if sys.argv[1:2] == ['verify']:
        sys.argv.pop(1)
        authenticate()
        with patch.object(verification, 'design', design), repaired_evaluation():
            verification.main()
    else:
        main()
