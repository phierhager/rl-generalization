"""Seal the composed live policy and reproduce disclosed engineering histories."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import live_composed_feedback_study as development
from wide_transfer import verify_scoped_feedback_portfolio as previous
from wide_transfer.verify import ROOT


LOCK = ROOT/'wide_transfer/composed-feedback-learner-lock.json'
REPLAYS = ROOT/'wide_transfer/composed-feedback-seal-replays.json'
SOURCES = ('WIDE_TRANSFER_COMPOSED_FEEDBACK_FREEZE.md', '.github/workflows/wide-transfer-composed-feedback-freeze.yml',
           '.github/workflows/wide-transfer-composed-feedback-external.yml',
           'wide_transfer/composed_feedback_external_study.py', 'wide_transfer/verify_composed_feedback.py',
           'wide_transfer/composed-feedback-seal-replays.json', 'wide_transfer/live-composed-feedback-lock.json',
           'wide_transfer/live-composed-feedback-verdict.json', 'wide_transfer/live-composed-feedback-signed-sources.csv',
           'wide_transfer/live_composed_feedback_study.py', 'wide_transfer/scoped_composed_feedback.py',
           'wide_transfer/policy_support_composition.py', 'wide_transfer/revisit_reference_study.py',
           'wide_transfer/scoped-feedback-learner-lock.json', 'wide_transfer/interventional_motion_external_headroom.py')
CASES = tuple((family,law,2006399) for family in sorted(development.FAMILIES) for law in development.laws(family))


def replay(identity):
    row = development.case(identity)
    wire = (json.dumps(row,sort_keys=True,separators=(',', ':'),allow_nan=False)+'\n').encode()
    return dict(identity=identity,sha256=sha256(wire).hexdigest(),arms=row['arms'])


def reproduce(workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(replay,CASES))


def manifest():
    previous.verify()
    development.seal()
    return {name:file_hash(ROOT/name) for name in SOURCES}


def verify():
    if read_json(LOCK)!=manifest():
        raise ValueError('the learner, registration, or scorer changed after sealing')
    return file_hash(LOCK)


def report(output):
    signature = verify()
    rows = reproduce(2)
    if json.loads(json.dumps(rows))!=read_json(REPLAYS):
        raise ValueError('the disclosed histories must reproduce before new task selection')
    output.parent.mkdir(parents=True,exist_ok=True)
    write_json(output,dict(learner=signature,disclosed_replays=rows))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    report(parser.parse_args().output)
