"""Verify the unchanged learner before selecting tasks with new evidence structures."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import repeated_readout_external_panel as qualified
from wide_transfer import repeated_readout_external_study as study
from wide_transfer import verify_repeated_readout_external as original
from wide_transfer.verify import ROOT


LOCK = ROOT/'wide_transfer'/'readout-boundary-learner-lock.json'
REPLAYS = ROOT/'wide_transfer'/'readout-boundary-freeze-replays.json'
CHECKS = ((qualified.NATIVE, 'stationary'), (qualified.NATIVE, 'actions'), (qualified.CONTINUOUS, 'dynamics'),
          (qualified.CONTINUOUS, 'observation'), (qualified.MEMORY_FAMILY, 'dynamics'), (qualified.MEMORY_FAMILY, 'objective'),
          (qualified.MEMORY_FAMILY, 'misdirected'), (qualified.REFUSAL, 'unspecified'), (qualified.REFUSAL, 'misdeclared'))
SOURCES = ('WIDE_TRANSFER_READOUT_BOUNDARY_FREEZE.md', '.github/workflows/wide-transfer-readout-boundary-freeze.yml',
           '.github/workflows/wide-transfer-readout-boundary.yml', 'wide_transfer/readout_boundary_study.py',
           'wide_transfer/verify_readout_boundary.py', 'wide_transfer/readout-boundary-freeze-replays.json',
           'wide_transfer/repeated-readout-external-panel-verdict.json',
           'wide_transfer/repeated-readout-external-signed-source-receipts.csv')


def commitment(row):
    payload = (json.dumps(row, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()
    return dict(family=row['family'], law=row['regime'], draw=row['draw'], sha256=sha256(payload).hexdigest())


def check(item):
    family, law = item
    return commitment(study.evaluate((family, law, qualified.ENGINEERING), qualified.__name__))


def manifest():
    return dict(qualified_learner=original.verify(), qualified_task_lock=qualified.lock(),
                sources={name: file_hash(ROOT/name) for name in SOURCES})


def verify():
    if read_json(LOCK) != manifest():
        raise ValueError('the qualified learner or the declared boundary evaluation changed')
    return file_hash(LOCK)


def report(output):
    signature = verify()
    previous = original.replay()
    if previous != read_json(original.REPLAYS):
        raise ValueError('the original disclosed replays changed')
    with ProcessPoolExecutor(max_workers=2) as pool:
        newest = list(pool.map(check, CHECKS))
    if newest != read_json(REPLAYS):
        raise ValueError('the signed qualifying engineering evidence changed')
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, dict(learner=signature, unchanged_learner=original.verify(), earlier_replays=previous,
                            qualifying_replays=newest))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    report(parser.parse_args().output)
